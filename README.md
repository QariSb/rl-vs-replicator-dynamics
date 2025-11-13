# RL vs Replicator Dynamics  
### Comparing Learning Dynamics Across Delayed Reward, Deceptive, and POMDP Tasks

This project evaluates the performance differences between **Replicator Dynamics** (stateless evolutionary-style update rule) and **Reinforcement Learning** (REINFORCE, with and without memory) across three classic challenges:

- **Delayed Reward Task** — requires temporal credit assignment  
- **Deceptive Multi-step Task** — contains a high-reward local optimum  
- **POMDP Task** — requires using memory/cues to disambiguate state  

The experiments reveal how RL can overcome limitations that trap stateless or evolutionary-style learning.

---

## 🔬 Overview

For each task, the project runs:

- **Replicator Dynamics**  
- **REINFORCE (stateless)**  
- **REINFORCE (with memory/cue)** — only in POMDP task  
- **10 random seeds**, averaged  
- **Mean ± standard deviation** curves  
- Final learned policies saved for inspection  

---

## 📊 Results Summary (High Level)

### ✔ Delayed Reward  
Replicator fails due to lack of temporal credit assignment.  
REINFORCE gradually discovers the full sequence.

### ✔ Deceptive Multi-step  
Replicator is drawn to the local optimum.  
REINFORCE finds a better global solution (with variance).

### ✔ POMDP  
Replicator and stateless RL ≈ random guessing.  
Memory-based RL > 0.7 accuracy by learning to use the cue.

---

## 🧪 Running the Experiments

### **1. Install dependencies**

```
pip install -r requirements.txt
```

### **2. Run the full experiment (10 seeds)**

```
python src/rl_vs_replicator_stats.py
```

This will:

- Run all 3 tasks × 10 seeds  
- Compute mean/std  
- Generate plots  
- Save policy dumps  
- Write summary files  

### **3. Outputs appear in `results/`**

Files created:

- `results_rl_replicator.npz` — full numpy arrays  
- `results_summary.json` — human-readable summary  
- `learning_curves_mean_std.png` — combined figure  

---

## 📁 Project Structure

```
rl-vs-replicator-dynamics/
│
├── src/
│   ├── rl_vs_replicator_stats.py
│   └── run_single_seed_example.py
│
├── results/
│   ├── results_rl_replicator.npz
│   ├── results_summary.json
│   └── learning_curves_mean_std.png
│
├── report/
│   ├── report.md
│   └── figures/
│
├── README.md
├── requirements.txt
└── LICENSE
```

---

## 📄 Requirements

```
numpy
matplotlib
tqdm
```

---

## 📘 Report (Optional)

A full write-up can be placed in:  

```
report/report.md  or  report/report.pdf
```

If you'd like, I can generate:

- A **full Markdown report**  
- A **LaTeX PDF-ready report**  
- A **short 1–2 page summary**  
- A **long research-style paper**  

Just tell me which format.

---

## 🤝 License

MIT License recommended — easy for academic sharing.

---

## 🙋 Contact / Questions

Feel free to ask for:

- Improvements to tasks  
- Stronger deceptive environments  
- Alternative RL algorithms  
- GPU-optimized version  
- Notebook version  

---

# 🚀 Ready to push to GitHub!

Copy everything into a new GitHub repo named:

### **`rl-vs-replicator-dynamics`**

Then run:

```
git init
git add .
git commit -m "Initial commit: RL vs Replicator Dynamics full project"
git branch -M main
git remote add origin <your_repo_URL>
git push -u origin main
```

---

If you'd like, I can also generate:

📁 A ZIP file of the full project  
📄 A 3-page PDF report  
⚙️ GitHub Actions CI  
🧪 Unit tests  
💡 More tasks to expand the project  

Just tell me!
# rl-vs-replicator-dynamics
