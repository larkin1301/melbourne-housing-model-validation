from dataclasses import dataclass
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
import pandas as pd
import debug as d

# Data structure to pass models without regenerating each time.
@dataclass
class ModelResult:
    model: DecisionTreeRegressor
    X: pd.DataFrame
    y: pd.Series
    predictions: object
    mae: float

def load_data(filepath: str) -> pd.DataFrame:
    try:
        data = pd.read_csv(filepath)
        d.log("Successfully loaded csv file.")
        d.log(data.describe())
        d.log(data.columns)
    except Exception as e:
        d.log(f"Error loading csv file: {e}", True)
        raise

    return data

def model_in_sample(filepath: str, features: list, max_leaf_nodes: int = None) -> ModelResult:
    """Return a model which is tested using data from within the training set."""

    data = load_data(filepath)

    # Selecting the prediction target.
    # Conventionally, this is stored as 'y'.
    y = data.Price

    # Features are typically stored as 'X'.
    X = data[features]

    # Examining the data
    d.log(X.describe())
    d.log(X.head())

    # Defining the model
    # random_state can take an integer to ensure same results for each run. 'random_state=1'
    model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state = 1)

    # Fit model
    model.fit(X, y)

    # Predictions based on the model.
    d.log("Making predictions for the following 5 houses:")
    d.log(X.head())
    d.log("The predictions are:")
    d.log(model.predict(X.head()))

    predictions = model.predict(X)

    # Model evaluation
    # Error definition is simple as we're working in integers: error = actual - predicted
    mae = mean_absolute_error(y, predictions)

    # The mean absolute error given here is the discrepency in dollars, calculated from the mean.
    d.log(mae)

    return ModelResult(
            model = model,
            X = X, 
            y = y, 
            predictions = predictions,
            mae = mae
            )

def model_test_split(filepath: str, features: list, max_leaf_nodes: int = None) -> ModelResult:
    """Return a model which is tested using data seperated from the training set prior
        to fitting."""
    
    data = load_data(filepath)
    
    y = data.Price
    X = data[features]

    d.log(X.describe())
    d.log(X.head())

    # Before defining the model, the data must be split so we've something beyond the
    # training data to test against.
    train_X, val_X, train_y, val_y = train_test_split(X, y, random_state = 0)

    model = DecisionTreeRegressor(max_leaf_nodes = max_leaf_nodes, random_state = 1)

    # Now using the split data for model fitting.
    model.fit(train_X, train_y)

    d.log("Making predictions for the following 5 houses:")
    d.log(val_X.head())
    d.log("The predictions are:")
    d.log(model.predict(val_X.head()))
    d.log("Original values were:")
    d.log(X.head())

    predictions = model.predict(val_X)

    mae = mean_absolute_error(val_y, predictions)

    d.log(mae)

    return ModelResult(
            model = model,
            X = X, 
            y = y, 
            predictions = predictions,
            mae = mae
            )

def get_mae(max_leaf_nodes: int, filepath:str, features: list ) -> float:
    """
    Return the mae of a model based on the number of max_leaf_nodes.
    
    Uses test_split to produce model.
    """
    model = model_test_split(filepath, features, max_leaf_nodes)
    return model.mae

def random_forest(filepath: str, features: list) -> ModelResult:
    """
    Return a random forest model.

    Random forest uses many trees, and it makes a prediction by averaging the predictions of
    each component tree. Generally, it has much better predicitive accuracy than a single
    decision tree (and works quite well in this context using the default perameters).
    """
    data = load_data(filepath)
    
    y = data.Price
    X = data[features]

    d.log(X.describe())
    d.log(X.head())

    train_X, val_X, train_y, val_y = train_test_split(X, y, random_state = 0)

    # Instead of using the DecisionTreeRegressor function, we use RandomForestRegressor
    model = RandomForestRegressor(random_state = 1)

    model.fit(train_X, train_y)
    predictions = model.predict(val_X)

    mae = mean_absolute_error(val_y, predictions)

    return ModelResult(
            model = model,
            X = X, 
            y = y, 
            predictions = predictions,
            mae = mae
            )


def main() -> None:
    d.DEBUG = False

    """
    This function produced a model which does not have seperate test data.
    Therefore, when we evaluate the margin of error is not truly representative of
    how the model may react when in contact with real world data. 
    """

    print("\n---------\nIn-sample and test-split models\n----\n")

    # These are a few features from the dataset, in reality you would likely use more.
    # These would be anything from the data that would impact the Price.
    features = ['Rooms', 'Bathroom', 'Landsize', 'Lattitude', 'Longtitude']

    melbourne_in_sample = model_in_sample('data/melb_data.csv', features)
    melbourne_test_split = model_test_split('data/melb_data.csv', features)

    """
    When comparing the errors generated by each model, its possible to see how poorly
    the in-sample model would have performed on data beyond its test set by evaluating the
    test-split models MAE. 

    A large discrepency between the two values is an indicator of the fallibility of the
    in-sample model.

    Due to the large discrepency, we can describe the in-sample model as being overfitted.
    Ultimately this is down to the model performing well on training data but poorly
    when tested against values from beyond its training set.

    The inverse of this would be underfitting, where a model fails to capture important
    distinctions and patterns in the data, so it performs poorly even in the training data.
    This would likely occur when you choose the wrong feature set, or if the data does not
    correlate to whatever you are trying to predict.

    Typically, under and over fitting should be held in balance, and we're aiming for a
    sweet spot between them when training models.
    """
    print(f"In sample model error was: {melbourne_in_sample.mae}")
    print(f"Test split model error was: {melbourne_test_split.mae}")
    print(f"\nTotal discrepency: {(melbourne_test_split.mae - melbourne_in_sample.mae)}\n")

    """
    A method for controlling the fitting of a model is by limiting the max leaf nodes
    a model can have. The more leaf nodes available to a model, the more we move towards
    overfitting by making the model too complex and therefore less versatile.

    By using something like the loop below, we can determine, roughly, the best tree size
    for an accurate model, then generate a model with that tree size to use on our
    actual data.
    """
    print("\n---------\nOver and under fitting the model.\n----\n")

    best_mae = float('inf')
    best_tree = None

    for max_leaf_nodes in [5, 50, 500, 5000]:
        mae = get_mae(max_leaf_nodes, 'data/melb_data.csv', features)
        print(f"Max leaf nodes: {max_leaf_nodes}, MAE: {mae}")
        if mae < best_mae:
            best_mae = mae
            best_tree = max_leaf_nodes

    print(f"\nThe best performing model had {best_tree} leaf nodes, with a MAE of {best_mae}.")

    """
    As we now know the parameters to produce the best model from our data, we can specify the
    max_leaf_nodes and use all the data for fitting.

    In a real-world scenario, we would now evaluate the data against more independant data,
    but this is beyond the scope of this project.
    """

    final_model = model_test_split('data/melb_data.csv', features, max_leaf_nodes=best_tree)

    reduction_percentage = ((melbourne_test_split.mae - final_model.mae) / melbourne_test_split.mae) * 100

    print(f"\nModel in sample mae: {melbourne_test_split.mae}")
    print(f"Final model mae: {final_model.mae}")
    print(f"Total difference: {melbourne_test_split.mae - final_model.mae}, or {reduction_percentage:.2f}%.")
    
    print("\n---------\nRandom Forest model\n----\n")

    forest_model = random_forest('data/melb_data.csv', features)

    reduction_percentage = ((final_model.mae - forest_model.mae ) / final_model.mae) * 100
    

    """
    The final model will stil have the best MAE, but this is only due to the steps taken
    to refine it. Using default parameters, the Random Forest model produces a lower reliable
    MAE than the Test Split model.
    
    """
    print(f"Random forest mae: {forest_model.mae}")
    print(f"Random forest is {reduction_percentage:.2f}% lower (better) than the final model\nand is using default parameters.")
   
    


if __name__ == "__main__":
    main()
