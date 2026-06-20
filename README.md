# Real Estate Price Prediction

A machine learning project dedicated to predicting housing prices using multiple regression techniques. This analysis demonstrates the end-to-end data science lifecycle, from data scaling and encoding to model evaluation and comparison.

## Dataset Description
The model is trained on a dataset named `Housing.csv`[cite: 2]. 
* **Target Variable:** `price`[cite: 2].
* **Numerical Features:** `area`, `bedrooms`, `bathrooms`, `stories`, and `parking`[cite: 2].
* **Categorical Features:** `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`, and `furnishingstatus`[cite: 2].

## Methodology
1. **Data Preprocessing:** 
   * Split the data into an 80% training set and a 20% testing set to ensure objective evaluation[cite: 2].
2. **Feature Engineering:** 
   * Applied `StandardScaler` to normalize the numerical variables[cite: 2]. 
   * Utilized `OneHotEncoder` (dropping the first category to avoid multicollinearity) to convert categorical text data into a machine-readable format[cite: 2].
3. **Modeling:** 
   * Built and trained a standard `LinearRegression` model using the combined processed features[cite: 2].
   * Developed a second model using `PolynomialFeatures` (degree=2) to capture complex interactions between the variables[cite: 2].

## Results & Evaluation
The two approaches yielded differing results on the test data:
* **Linear Regression:** Achieved an R-squared score of ~0.56, an RMSE of ~1,236,541, and a Mean Absolute Error (MAE) of ~919,593[cite: 2].
* **Polynomial Regression:** Achieved a lower R-squared score of ~0.41 and a higher MAE of ~1,020,743[cite: 2]. This indicates that adding degree-2 polynomial features likely introduced overfitting on the training data, making the simpler linear model the better performer for this specific dataset.

## How to Run Locally
1. Clone this repository to your local machine.
2. Ensure you have Python installed along with the required libraries: `pip install numpy pandas scikit-learn jupyter`.
3. Place `Housing.csv` in the same directory as the notebook.
4. Open your terminal or command prompt, navigate to the folder, and run `jupyter notebook`.
5. Open the `.ipynb` file and run the cells sequentially to view the data transformations and predictions.
