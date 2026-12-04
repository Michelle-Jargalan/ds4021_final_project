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

## Dataset split update

For the prerequisite document, we split all 100,795 markets into training and reporting sets before filtering. After talking with Professor, we filtered the dataset to 20,574 closed Yes/No markets with a clear winner. We then made a new 80/20 split stratified by outcome so the two sets had similar proportions of Yes and No markets.
|                                   | Prerequisite | Revised split |

|-----------------------------------|-------------:|-----------------:|

| Markets used to create the split  | 100,795      | 20,574           |

| Markets assigned to training      | 80,636       | 16,459           |

| Markets assigned to reporting     | 20,159       | 4,115            |

| Eligible Yes/No training markets  | 16,084       | 16,459           |

| No outcomes in eligible training data  | 72.8%   | 72.93%           |

| Yes outcomes in eligible training data | 27.2%   | 27.07%           |

The revised training and reporting files share zero market IDs. Because we created a new split, 3,279 markets from the prerequisite reporting set are in the revised training set.
