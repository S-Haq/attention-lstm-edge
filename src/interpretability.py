import captum.attr as attr
from src.model_def import AttentionLSTM

def explain_model(model, input_tensor):
    # Integrated Gradients or Layer Conductance
    ig = attr.IntegratedGradients(model)
    attributions = ig.attribute(input_tensor)
    return attributions

