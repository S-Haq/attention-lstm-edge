import torch
import captum.attr as attr
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.append('/home/shaq/attention-lstm-edge')
from src.model_def import DualFusionModel
from src.data_pipeline import create_dual_dataloaders

def explain_model(model_path, data_path='dataset/synthetic_clinical_data_with_20_factors.csv'):
    scaler_path = '/tmp/scaler.pkl'
    import pickle
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    tab_dim = scaler.n_features_in_
    model = DualFusionModel(tab_dim=tab_dim, text_dim=768, hidden_dim=128)
    model.load_state_dict(torch.load(model_path + '.pth'))
    model.eval()

    # Data
    _, val_loader, scaler = create_dual_dataloaders(data_path, batch_size=1)
    batch = next(iter(val_loader))

    # Integrated Gradients on logits w.r.t tab/text
    ig_tab = attr.IntegratedGradients(model)
    ig_text = attr.IntegratedGradients(model)

    tab_attr = ig_tab.attribute((batch['tab_seq'], batch['text_seq']), target=0)
    text_attr = ig_text.attribute((batch['tab_seq'], batch['text_seq']), target=0)

    # Plot
    fig, axes = plt.subplots(1, 2)
    sns.heatmap(tab_attr[0][0].detach().numpy().mean(0), ax=axes[0], title='Tabular Attr')
    sns.heatmap(text_attr[1][0].detach().numpy().mean(0), ax=axes[1], title='Text Attr')
    plt.savefig('interpretability.png')
    print("Heatmaps saved: interpretability.png")
    print("Tab attr sum:", tab_attr[0].sum().item())
    print("Text attr sum:", text_attr[1].sum().item())

    # δ margin consistency check
    with torch.no_grad():
        logits, Z_coda, skip_logits = model(batch['tab_seq'], batch['text_seq'])
        delta = torch.abs(torch.sigmoid(logits) - torch.sigmoid(skip_logits)).mean().item()
        print(f"δ margin: {delta:.4f}")

if __name__ == "__main__":
    explain_model('weights/phase1.pth')

