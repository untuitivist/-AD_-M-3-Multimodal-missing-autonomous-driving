from .base_task_model import BasePredictionModel
from . import register_model


@register_model("prediction_film")
class PredictionFiLM(BasePredictionModel):
    def __init__(self, feat_dim=512, film_hidden_dim=256, pred_len=6):
        super().__init__("film", feat_dim, film_hidden_dim, pred_len=pred_len)


@register_model("prediction_opm")
class PredictionOPM(BasePredictionModel):
    def __init__(self, feat_dim=512, film_hidden_dim=256, pred_len=6,
                 p_exe=0.7, q_base=0.4):
        super().__init__("opm", feat_dim, film_hidden_dim, pred_len=pred_len,
                         p_exe=p_exe, q_base=q_base)


@register_model("prediction_ogm")
class PredictionOGM(BasePredictionModel):
    def __init__(self, feat_dim=512, film_hidden_dim=256, pred_len=6,
                 alpha=1.0, modulation_starts=0, modulation_ends=80):
        super().__init__("ogm", feat_dim, film_hidden_dim, pred_len=pred_len,
                         alpha=alpha, modulation_starts=modulation_starts,
                         modulation_ends=modulation_ends)


@register_model("prediction_scale_shift")
class PredictionScaleShift(BasePredictionModel):
    def __init__(self, feat_dim=512, film_hidden_dim=256, pred_len=6):
        super().__init__("scale_shift", feat_dim, film_hidden_dim, pred_len=pred_len)


@register_model("prediction_add_layer")
class PredictionAddLayer(BasePredictionModel):
    def __init__(self, feat_dim=512, film_hidden_dim=256, pred_len=6):
        super().__init__("add_layer", feat_dim, film_hidden_dim, pred_len=pred_len)


@register_model("prediction_add_matrix")
class PredictionAddMatrix(BasePredictionModel):
    def __init__(self, feat_dim=512, film_hidden_dim=256, pred_len=6, r=32):
        super().__init__("add_matrix", feat_dim, film_hidden_dim, pred_len=pred_len, r=r)
