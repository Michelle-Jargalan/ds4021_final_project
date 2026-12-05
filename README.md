# DS4021 Machine Learning Final Project

### Authors: Max G, Michelle J, and Kavan W.

[CLICK HERE ](https://docs.google.com/document/d/1P2uIGn_ojo2I9igLyMkE7bxGcoA1xyxvQNXMytXRNTU/edit?usp=sharing) to view our project pre-req file.

## Model Assignments

- **Max Guryan:** Option 3, one neural network implemented and trained in PyTorch
- **Michelle Jargalan:** Option 2, one bagging-type model and one boosting-type model
- **Kavan Wills:** Option 1, a penalized linear model and a support vector machine

## Setup

Requires Python 3.12 or newer (developed on Python 3.13). Check your version with `python3 --version`.

1. Create a virtual environment: `python3 -m venv .venv` (Windows: `python -m venv .venv`)
2. Activate it:
   - macOS/Linux: `source .venv/bin/activate`
   - Windows: `.venv\Scripts\activate`
3. Install packages: `pip install -r requirements.txt`
4. Open the notebook and select the `.venv` kernel.

### Split history and final evaluation

This is a section to explain some discrepancies regarding our original holdout set. We are aware that retaining the original holdout set is important to this project, so this section along with our discussion with Professor Rasero is here for documentation and grading context.

Our submitted prerequisite document from November 17 describes the original 80/20 split of all 100,795 markets, with 20,159 markets reserved for reporting. After submission, Professor Rasero wanted to clarify our outcome variable with us. 

On November 22, when we updated the outcome variable as per Professor Rasero's request, we also mistakenly created a new 80/20 split after filtering the data to 20,574 eligible Yes/No markets. That split contained 16,459 training markets and 4,115 reporting markets. The revised reporting set was created before Professor Rasero marked the prerequisite complete on November 22, and we did not use it for training or model selection. 

The prerequisite PDF still describes the November 17 split. We didn't realize the discrepancy until Dec 3 when we were working on our individual components. All three individual notebooks ended up using the November 22 training set. The November 22 training and reporting sets had no market IDs in common with each other. 3,279 markets from the November 17 reporting set were assigned to training in the November 22 split. 

We disclosed this issue to Professor Rasero on Dec 5. He confirmed that we should leave the individual notebooks as submitted. For the final group evaluation, he said that we should use the original reporting set, retain only the eligible YES/NO markets, and exclude any observations that were subsequently used for training or model selection by any group member. 
