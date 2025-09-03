# Avalanche Strategies Experiments  

This repository contains experiments using the **Avalanche Continual Learning Framework**. The focus is on understanding and implementing **Naive, Replay, and Elastic Weight Consolidation (EWC) strategies** on benchmark datasets.  

---

## 📌 Project Overview  
- Learn the basics of **continual learning** and the problem of **catastrophic forgetting**.  
- Implement and compare three strategies: **Naive, Replay, EWC**.  
- Understand the **end-to-end workflow** of the Avalanche framework.  
- Build a foundation for exploring **advanced continual learning methods**.  

---

## ⚙️ Installation  
Clone the repository:  
```bash
git clone https://github.com/<your-username>/avalanche-strategies.git
cd avalanche-strategies

```

Install dependencies:
```bash
pip install avalanche-lib torch torchvision
```

(Optional) create a virtual environment:
```bash
python -m venv cl-env
source cl-env/bin/activate   # On Linux/Mac
cl-env\Scripts\activate     # On Windows
```

#📊 Implemented Strategies

1. Naive Strategy
	•	Trains tasks sequentially without any special mechanism.
	•	Serves as a baseline for other strategies.
	•	Drawback: Suffers from catastrophic forgetting.

2. Replay Strategy
	•	Stores a small buffer of old samples.
	•	Rehearses them along with new task data during training.
	•	Improves stability but requires extra memory.

3. Elastic Weight Consolidation (EWC)
	•	Regularization-based method.
	•	Protects important weights using the Fisher Information Matrix.
	•	Reduces forgetting but increases computation.

📂 Repository Structure
```bash
avalanche-strategies/
│── naive/         # Naive strategy experiments
│── replay/        # Replay strategy experiments
│── ewc/           # EWC strategy experiments
│── results/       # Accuracy graphs, logs
│── README.md      # Project documentation
```

🚀 How to Run

Example: Running Naive strategy on SplitMNIST
```bash
python naive/naive_splitmnist.py
```
Running Replay strategy:
```bash
python replay/replay_splitmnist.py
```
Running EWC strategy:
```bash
python ewc/ewc_splitmnist.py
```
---
📈 Results & Observations
	•	Naive: High forgetting, accuracy drops quickly on older tasks.
	•	Replay: More stable performance, requires memory storage.
	•	EWC: Preserves old knowledge, slower training due to regularization.

---

🔮 Future Work
	•	Add advanced strategies (GEM, A-GEM, SI).
	•	Test on larger datasets (CORe50, TinyImageNet).
	•	Explore hybrid methods combining replay and regularization.

---
 👨‍💻 Author

K. AtchyuthNaidu
4th Year ECE Student | Researcher in Continual Learning

