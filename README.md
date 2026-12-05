# Iris Classification with Random Forest

Classifies iris flowers into three species using a Random Forest tuned with GridSearchCV.

## Workflow

1. Load the Iris dataset from scikit-learn
2. Explore it with a Seaborn pair plot
3. Split 80/20 with `StratifiedShuffleSplit`
4. Tune hyperparameters with 5-fold `GridSearchCV`
5. Evaluate with accuracy, confusion matrix and classification report
6. Plot feature importance

## Result

**97% accuracy** on the test set (29 of 30 samples correct, `random_state=42`). Results may vary slightly with library versions.

## Technologies

Python 3, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## How to run

```bash
git clone https://github.com/jukantiabhilash10/MACHINE-LEARNING-MODEL-IMPLEMENTATION.git
cd MACHINE-LEARNING-MODEL-IMPLEMENTATION
pip install -r requirements.txt
python iris_classification.py
```

Close each plot window to continue.

## Output

![Output 1](https://github.com/user-attachments/assets/7abbf6cf-eb16-42ab-9769-a5046cfc6755)

![Output 2](https://github.com/user-attachments/assets/6fbd32ab-f34f-41a1-8844-8a35003e8466)

![Output 3](https://github.com/user-attachments/assets/bdcfff8b-566c-42ba-a3d3-0b66e8c81510)

![Output 4](https://github.com/user-attachments/assets/e4cb0f30-32e8-470b-a13d-97957c0a5efc)

## Internship details

Built during a Python Programming internship at **CODTECH IT Solutions** (10 February to 10 March 2025).

- Intern: Jukanti Abhilash (ID: CT08RXS)
- Mentor: Neela Santhosh
