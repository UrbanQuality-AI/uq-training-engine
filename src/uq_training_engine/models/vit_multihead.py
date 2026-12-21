import timm
import torch
import torch.nn as nn


class ViTMultiHead(nn.Module):
    """
    ViT backbone (timm) with a small MLP head predicting six urban-quality scores.

    Concatenates CLS and mean patch embeddings (excluding register tokens);
    supports raw and gradient-weighted per-dimension attention map extraction.

    Example::
        In: ViTMultiHead("vit_base_patch14_reg4_dinov2.lvd142m", freeze=False)
        Out: module with ``backbone`` and ``head`` submodules
    """

    def __init__(self, model_name: str, freeze: bool = False) -> None:
        """
        Create the timm model and a two-tower MLP mapping ``2 * feat_dim -> 6`` outputs.

        :param model_name: timm model identifier (``num_classes=0``, feature extractor).
        :param freeze: If True, backbone parameters are not trainable.
        :return: None.

        Example::
            In: ViTMultiHead("vit_base_patch14_reg4_dinov2.lvd142m", freeze=True)
            Out: ViTMultiHead instance
        """
        super().__init__()
        # num_classes=0: feature extractor; dynamic_img_size allows non-fixed input sizes at inference.
        self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True)
        feat_dim = int(self.backbone.num_features)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Linear(feat_dim * 2, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 6),
        )
        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: backbone features, CLS + mean-pool patch fusion, six-head scores.

        Mean pooling skips CLS/register prefix tokens so only spatial patches contribute.

        :param x: Batch of images ``(B, C, H, W)``.
        :return: Tensor ``(B, 6)`` — one score per category per image.

        Example::
            In: model(batch_tensor)
            Out: tensor of shape (32, 6) for batch size 32
        """
        features = self.backbone.forward_features(x)
        # Fuse CLS and mean patch embedding; skip prefix tokens (CLS + registers).
        num_prefix = self.backbone.num_prefix_tokens
        cls_token = features[:, 0]
        patch_tokens = features[:, num_prefix:].mean(dim=1)
        combined = torch.cat([cls_token, patch_tokens], dim=1)
        return self.head(combined)

    @torch.no_grad()
    def forward_with_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute predictions and raw last-layer ``[CLS]``-to-patch attention maps.

        Register/prefix tokens are excluded from the patch grid.

        :param x: Batch of images ``(B, C, H, W)``.
        :return: Tuple ``(scores, attn_map)`` where ``scores`` has shape ``(B, 6)`` and
                 ``attn_map`` has shape ``(B, num_heads, grid_h, grid_w)``.

        Example::
            In: model.forward_with_attention(batch_tensor)
            Out: (scores of shape (B, 6), attn maps of shape (B, 12, 21, 21))
        """
        last_attn = self.backbone.blocks[-1].attn
        captured_attn: list[torch.Tensor] = []

        # fused_attn uses SDPA and never materializes the attention matrix for the hook.
        prev_fused = getattr(last_attn, "fused_attn", False)
        last_attn.fused_attn = False

        def _hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
            captured_attn.append(inputs[0].detach())

        handle = last_attn.attn_drop.register_forward_hook(_hook)
        try:
            scores = self.forward(x)
        finally:
            handle.remove()
            last_attn.fused_attn = prev_fused

        attn = captured_attn[0]  # (B, num_heads, N, N)
        num_prefix = self.backbone.num_prefix_tokens
        cls_to_patches = attn[:, :, 0, num_prefix:]  # (B, num_heads, grid_h * grid_w)

        patch_h, patch_w = self.backbone.patch_embed.patch_size
        grid_h = x.shape[2] // patch_h
        grid_w = x.shape[3] // patch_w
        attn_map = cls_to_patches.reshape(x.shape[0], attn.shape[1], grid_h, grid_w)

        return scores, attn_map

    def forward_with_per_dim_attention(
        self,
        x: torch.Tensor,
        categories: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute predictions and directional gradient-weighted attention maps per category.

        Positive maps keep patches that raise a category score; negative maps keep patches
        that lower it. Gradients are taken w.r.t. last-layer attention weights.

        :param x: Batch of images ``(B, C, H, W)``.
        :param categories: Optional list of category indices (0..5). Defaults to all 6 categories.
        :return: Tuple ``(scores, pos_maps, neg_maps)``:
                 - ``scores``: ``(B, 6)`` raw predicted scores
                 - ``pos_maps``: ``(B, len(categories), grid_h, grid_w)`` positive contributions
                 - ``neg_maps``: ``(B, len(categories), grid_h, grid_w)`` negative contributions

        Example::
            In: model.forward_with_per_dim_attention(batch_tensor, categories=[0])
            Out: (scores, pos maps, neg maps) with one map per requested category
        """
        if categories is None:
            categories = list(range(6))

        last_attn = self.backbone.blocks[-1].attn
        captured_attn: list[torch.Tensor] = []

        # Materialize attention weights so autograd can differentiate through them.
        prev_fused = getattr(last_attn, "fused_attn", False)
        last_attn.fused_attn = False

        def _hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
            # Keep the computation graph intact for autograd.
            captured_attn.append(inputs[0])

        handle = last_attn.attn_drop.register_forward_hook(_hook)
        try:
            with torch.enable_grad():
                x_req = x.detach().requires_grad_(True)
                scores = self.forward(x_req)
                attn = captured_attn[0]  # (B, num_heads, N, N)

                num_prefix = self.backbone.num_prefix_tokens
                patch_h, patch_w = self.backbone.patch_embed.patch_size
                grid_h = x.shape[2] // patch_h
                grid_w = x.shape[3] // patch_w

                pos_maps_list: list[torch.Tensor] = []
                neg_maps_list: list[torch.Tensor] = []

                for idx, cat_idx in enumerate(categories):
                    retain = idx < len(categories) - 1
                    grad = torch.autograd.grad(
                        outputs=scores[:, cat_idx].sum(),
                        inputs=attn,
                        retain_graph=retain,
                    )[
                        0
                    ]  # (B, num_heads, N, N)

                    cls_attn = attn[:, :, 0, num_prefix:]  # (B, H, P)
                    cls_grad = grad[:, :, 0, num_prefix:]  # (B, H, P)

                    product = cls_attn * cls_grad

                    pos_cam = product.clamp(min=0).mean(dim=1).reshape(x.shape[0], grid_h, grid_w)
                    neg_cam = (-product).clamp(min=0).mean(dim=1).reshape(x.shape[0], grid_h, grid_w)

                    pos_maps_list.append(pos_cam.detach())
                    neg_maps_list.append(neg_cam.detach())
        finally:
            handle.remove()
            last_attn.fused_attn = prev_fused

        pos_maps = torch.stack(pos_maps_list, dim=1)  # (B, C, grid_h, grid_w)
        neg_maps = torch.stack(neg_maps_list, dim=1)  # (B, C, grid_h, grid_w)
        return scores.detach(), pos_maps, neg_maps
