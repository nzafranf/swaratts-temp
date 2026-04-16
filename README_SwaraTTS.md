# SwaraTTS: Adaptive Speech Synthesis System

SwaraTTS is a specialized extension of the StyleTTS-2 architecture, optimized for Indonesian and English speech synthesis. It introduces a modular, dimension-agnostic backbone and replaces traditional diffusion-based sampling with a more efficient Flow Matching framework coupled with neural schedule prediction.

## 🚀 Key Architectural Novelties

### 1. Text Frontend: PL-BERT BPE Integration
Replaces the standard phoneme-level CNN encoder with a pre-trained **PL-BERT (ALBERT)** model.
*   **Sub-word Modeling:** Uses Byte Pair Encoding (BPE) for robust handling of diverse vocabularies.
*   **Internal manifold:** Projects BERT's 768-dim hidden states to a 256-dim space using a dedicated linear layer.
*   **Global Context:** Derives sentence-level conditioning `c` via mask-aware mean pooling.

### 2. Style Generation: Conditional Flow Matching (CFM)
Bypasses the complexity of Score-matching Diffusion for a more principled Vector Field approach.
*   **Informed Prior:** Maps text context to an initial noise distribution $(\mu_0, \sigma_0)$, providing a "warm start" for style sampling.
*   **Optimal Transport (OT):** Utilizes straight-line probability paths between noise and target style, enabling high-quality sampling in as few as 2-6 steps.
*   **Transformer Velocity Field:** A 6-layer Transformer encoder predicts the style trajectory based on time, text context, and current state.

### 3. Adaptive Inference: Neural Schedule Predictor (NSP)
Introduces a learnable mechanism to determine the optimal compute budget per sentence.
*   **Non-uniform Grids:** Predicts a set of $K$ timesteps $\{\tau_1, \dots, \tau_K\}$ that are optimized for the specific text.
*   **Differentiable SoftSort:** Ensures predicted timesteps are strictly monotonic: $0 < \tau_1 < \dots < \tau_K < 1$.
*   **Variable RTF:** Automatically switches between "Simple" (K=2) and "Complex" (K=6) inference modes based on text difficulty.

### 4. Generative Backbone: Abel Modular Layers
Adopts the **Abel** system for structural consistency across all modules.
*   **Dimension Agnostic:** Uses `BlockFactory` to define 1D and 2D blocks (Conv, ResNet, etc.) without hard-coding dimensions.
*   **AdaIN Conditioning:** Injected style information into the generator via Adaptive Instance Normalization layers embedded within the residual blocks.

### 5. Efficient Training: "No SLM" Architecture
Refactors the discriminator pipeline to reduce computational overhead.
*   **Removed SLMs:** Eliminates WavLM/HuBERT dependencies from the discriminator loss.
*   **Focused Objectives:** Relies on Multi-Period (MPD) and Multi-Resolution (MRD) discriminators, significantly reducing VRAM usage and accelerating convergence.

---

## 🛠 Project Structure

- `models/plbert.py`: PL-BERT wrapper and BPE text encoder.
- `models/style_flow.py`: Flow Matching components (InformedPrior, VelocityField).
- `models/nsp.py`: Neural Schedule Predictor and SoftSort logic.
- `utils/ode.py`: Custom ODE integrator for non-uniform step sizes.
- `Modules/swara_generator.py`: Abel-integrated iSTFTNet with AdaIN.
- `train_swara.py`: Specialized two-phase training script.
- `Configs/config_swara.yml`: Optimized hyperparameters for the SwaraTTS architecture.

---

## 📈 Training Procedure

### Phase 1: FM Foundation (200k steps)
Trains the Velocity Field and Informed Prior using uniform time sampling.
- **Goal:** Learn the core style manifold.
- **Loss:** $L_{total} = L_{FM} + 0.1 \cdot L_{div} + L_{adv} + L_{mel} + L_{dur} + L_{f0}$

### Phase 2: NSP Training (100k steps)
Freezes the Flow Matching parameters and trains the Neural Schedule Predictor.
- **Goal:** Optimize inference speed via adaptive timestep selection.
- **Loss:** $L_{NSP} = ||ODE\_solve(v_\theta, s_0, NSP(c)) - s_1||^2$

---

## 📊 Summary Comparison

| Feature | StyleTTS2 | SwaraTTS |
| :--- | :--- | :--- |
| **Encoder** | CNN/LSTM (Phoneme) | PL-BERT (BPE) |
| **Sampling** | Score Diffusion | Flow Matching (OT) |
| **Scheduling** | Fixed / Uniform | Neural Predictor (Adaptive) |
| **Discriminator** | MPD + MRD + WavLM | MPD + MRD (No SLM) |
| **RTF Control** | Fixed Steps | Variable (K=2 to K=6) |
