import numpy as np

def descriptive_statistics(df):
    """Returnerar medelvärde, median, min och max för fem kolumner."""
    columns = ["age", "weight", "height", "systolic_bp", "cholesterol"]
    statistics = df[columns].describe()
    return statistics.loc[["mean", "50%", "min", "max"]]

class HealthAnalyzer:
    """Analyserar data från hälsostudien."""

    def __init__(self, df):
        """Sparar studiens data."""
        self.df = df

    def summary(self):
        """Returnerar beskrivande statistik för studiens data."""
        return descriptive_statistics(self.df)
    
    def blood_pressure_regression(self):
        """Beräknar multipel linjär regression med ålder och vikt."""
        data = self.df[["age", "weight", "systolic_bp"]].dropna()
        age = data["age"].values
        weight = data["weight"].values
        blood_pressure = data["systolic_bp"].values
        ones_column = np.ones_like(age)
        design_matrix = np.column_stack((ones_column, age, weight))
        transposed_design = design_matrix.T
        gram_matrix = transposed_design @ design_matrix
        design_response = transposed_design @ blood_pressure
        intercept, age_coef, weight_coef = (np.linalg.inv(gram_matrix) @ design_response)
        return intercept, age_coef, weight_coef