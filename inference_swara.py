import torch
import yaml
from munch import Munch
from models import build_model
from Utils.ASR.models import ASRCNN
from Utils.JDC.model import JDCNet
from utils.ode import odeint_custom
import torchaudio

def generate_speech(text_indices, model, device):
    """
    text_indices: torch.Tensor [1, T_text] BPE indices
    """
    model.eval()
    with torch.no_grad():
        # 1. Text Encoding
        text_mask = torch.ones_like(text_indices).to(device)
        h_text, c = model.text_encoder(text_indices, text_mask)
        
        # 2. Schedule Prediction
        tau, is_complex = model.nsp(c)
        # Dynamic K selection: if simple, use only 2 steps
        complex_logits = torch.softmax(is_complex, dim=-1)
        if complex_logits[0, 1] < 0.5:
            tau = tau[:, :2] # Simple sentence, use 2 steps
            print("Using 2-step adaptive schedule (Simple)")
        else:
            print(f"Using 6-step adaptive schedule (Complex)")

        # 3. Style Sampling
        mu_0, sigma_0 = model.informed_prior(c)
        s_0 = mu_0 # Start with mean or sample
        
        # 4. FM Integration (ODE Solve)
        s_1 = odeint_custom(model.velocity_field.forward, s_0, tau, condition=c)
        
        # 5. Waveform Generation
        # Note: In real inference, asr comes from duration predictor + aligner
        # Here we mock asr for demonstration
        asr = h_text # simplified
        wav = model.decoder(asr, s_1)
        
        return wav

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = yaml.safe_load(open("Configs/config_swara.yml"))
    model_params = recursive_munch(config['model_params'])
    
    # Mock components for initialization
    text_aligner = None 
    pitch_extractor = None
    from Utils.PLBERT.util import load_plbert
    plbert = load_plbert(config['PLBERT_dir'])
    
    model = build_model(model_params, text_aligner, pitch_extractor, plbert)
    model.to(device)
    
    # Example BPE indices
    text_indices = torch.randint(0, 30000, (1, 20)).to(device)
    wav = generate_speech(text_indices, model, device)
    
    print(f"Generated waveform shape: {wav.shape}")
    # torchaudio.save("output.wav", wav.cpu(), 24000)
