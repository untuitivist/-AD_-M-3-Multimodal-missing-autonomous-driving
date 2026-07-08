"""6类深度补全模型：每种调制方法对应一个模型。"""

from .base_task_model import BaseDepthModel
from . import register_model


@register_model("depth_film")
class DepthFiLM(BaseDepthModel):
    def __init__(self, feat_dim=512, film_hidden_dim=256):
        super().__init__("film", feat_dim, film_hidden_dim)


@register_model("depth_opm")
class DepthOPM(BaseDepthModel):
    def __init__(self, feat_dim=512, film_hidden_dim=256,
                 p_exe=0.7, q_base=0.4):
        super().__init__("opm", feat_dim, film_hidden_dim,
                         p_exe=p_exe, q_base=q_base)


@register_model("depth_ogm")
class DepthOGM(BaseDepthModel):
    def __init__(self, feat_dim=512, film_hidden_dim=256,
                 alpha=1.0, modulation_starts=0, modulation_ends=80):
        super().__init__("ogm", feat_dim, film_hidden_dim,
                         alpha=alpha, modulation_starts=modulation_starts,
                         modulation_ends=modulation_ends)


@register_model("depth_scale_shift")
class DepthScaleShift(BaseDepthModel):
    def __init__(self, feat_dim=512, film_hidden_dim=256):
        super().__init__("scale_shift", feat_dim, film_hidden_dim)


@register_model("depth_add_layer")
class DepthAddLayer(BaseDepthModel):
    def __init__(self, feat_dim=512, film_hidden_dim=256):
        super().__init__("add_layer", feat_dim, film_hidden_dim)


@register_model("depth_add_matrix")
class DepthAddMatrix(BaseDepthModel):
    def __init__(self, feat_dim=512, film_hidden_dim=256, r=32):
        super().__init__("add_matrix", feat_dim, film_hidden_dim, r=r)
