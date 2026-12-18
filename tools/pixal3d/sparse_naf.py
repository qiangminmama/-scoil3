"""Apply only to a private Pixal3D training copy. Keep dense inference unchanged."""
from pathlib import Path
import sys


def patch(source):
    def replace_after(text, anchor, before, after):
        start = text.index(before, text.index(anchor))
        return text[:start] + after + text[start + len(before):]

    model = "class DinoV3ProjFeatureExtractor("
    forward = source.index("    def forward(", source.index(model))
    end = source.index("    ) ->", forward)
    if "sparse_coords" in source[forward:end]:
        raise ValueError("Already patched")
    source = source[:end] + "        sparse_coords: Optional[torch.Tensor] = None,\n" + source[end:]
    source = replace_after(source, model, "            # --- High-resolution branch", """            def select_surface(features):
                if sparse_coords is None:
                    return features
                r = self.grid_resolution
                b, x, y, z = sparse_coords.long().unbind(1)
                return features.reshape(B, r, r, r, -1)[b, x, y, z]

            z_proj_lr = select_surface(z_proj_lr)
            # --- High-resolution branch""")
    source = replace_after(source, model, "                # Concatenate lr and hr", """                del hr_features
                z_proj_hr = select_surface(z_proj_hr)
                # Concatenate lr and hr""")
    encoder = "    def encode_image_proj("
    source = replace_after(source, encoder, "        outputs = self.image_cond_model(", """        extractor = getattr(self, '_image_cond_module', self.image_cond_model)
        sparse = coords is not None and type(extractor) is DinoV3ProjFeatureExtractor
        outputs = self.image_cond_model(""")
    source = replace_after(source, encoder, "            transform_matrix=transform_matrix,", """            transform_matrix=transform_matrix,
            **({'sparse_coords': coords} if sparse else {}),""")
    source = replace_after(source, encoder, "        if coords is not None:", "        if coords is not None and not sparse:")
    compile(source, "image_conditioned_proj.py", "exec")
    return source


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.write_text(patch(path.read_text()))
