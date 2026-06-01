# Machine Learning — DAT7303 Module
# University of Greater Manchester, 2025
#
# Compares 6 regression models on Miami property
# sale price data (11 geospatial + structural features):
#   - Linear Regression (baseline)
#   - SVR Radial, Linear, Polynomial
#   - Decision Tree
#   - Random Forest (winner: R² = 0.91)
#
# Dataset: Miami Housing (Kaggle)
# See data/README_data.md for download instructions

# Load required libraries
library(tidyverse)  # For data manipulation and visualization
library(caret)      # For machine learning tools
library(e1071)      # For support vector regression
library(rpart)      # For decision trees
library(randomForest)  # For random forest
library(reshape2)
library(ggplot2)

# Load the data
data <- read.csv("Miami-housing.csv")

# Select features for modeling
features <- c("LND_SQFOOT", "TOT_LVG_AREA", "SPEC_FEAT_VAL", "RAIL_DIST", "OCEAN_DIST", "WATER_DIST", "CNTR_DIST", "SUBCNTR_DI", "HWY_DIST", "age", "structure_quality")
target <- "SALE_PRC"


# Prepare the data - Select only the columns we need for modeling
model_data <- data[, c(features, target)]

# Remove any rows with missing values
model_data <- na.omit(model_data)


# Split the data into training and testing sets
set.seed(123)

# Create an index for splitting the data, using 80% for training
train_index <- createDataPartition(model_data$SALE_PRC, p = 0.8, list = FALSE)

train_data <- model_data[train_index, ]
test_data <- model_data[-train_index, ]


# Function to evaluate models - Mean Squared Error (MSE) and R-squared (R2)
evaluate_model <- function(predictions, actuals) {
  mse <- mean((predictions - actuals)^2)
  r2 <- 1 - sum((actuals - predictions)^2) / sum((actuals - mean(actuals))^2)
  return(list(mse = mse, r2 = r2))
}


# 1. Standard Regression (Linear Regression)
#linear regression model using all features
lm_model <- lm(SALE_PRC ~ ., data = train_data)

# Make predictions on the test data
lm_predictions <- predict(lm_model, newdata = test_data)

# Evaluate the model performance
lm_eval <- evaluate_model(lm_predictions, test_data$SALE_PRC)


# 2. Support Vector Regression
# a.SVR model with a radial kernel
svr_radial_model <- svm(SALE_PRC ~ ., data = train_data, kernel = "radial")

# Make predictions on the test data
svr_radial_predictions <- predict(svr_radial_model, newdata = test_data)

# Evaluate the model performance
svr_radial_eval <- evaluate_model(svr_radial_predictions, test_data$SALE_PRC)

#b.SVR with Linear Kernel
#SVR model with a linear kernel
svr_linear_model <- svm(SALE_PRC ~ ., data = train_data, kernel = "linear")

# Make predictions on the test data
svr_linear_predictions <- predict(svr_linear_model, newdata = test_data)

# Evaluate the model performance
svr_linear_eval <- evaluate_model(svr_linear_predictions, test_data$SALE_PRC)

#c. SVR with Polynomial Kernel
#SVR model with a polynomial kernel (degree 3)
svr_poly_model <- svm(SALE_PRC ~ ., data = train_data, kernel = "polynomial", degree = 3)

# Make predictions on the test data
svr_poly_predictions <- predict(svr_poly_model, newdata = test_data)

# Evaluate the model performance
svr_poly_eval <- evaluate_model(svr_poly_predictions, test_data$SALE_PRC)


# 3. Decision Tree
# Fit a decision tree model for regression 
dt_model <- rpart(SALE_PRC ~ ., data = train_data)

# Make predictions on the test data
dt_predictions <- predict(dt_model, newdata = test_data)


# Evaluate the model performance
dt_eval <- evaluate_model(dt_predictions, test_data$SALE_PRC)


# 4. Random Forest
# Fit a random forest model with 100 trees
rf_model <- randomForest(SALE_PRC ~ ., data = train_data, ntree = 100)

# Make predictions on the test data
rf_predictions <- predict(rf_model, newdata = test_data)

# Evaluate the model performance
rf_eval <- evaluate_model(rf_predictions, test_data$SALE_PRC)



# Print the evaluation metrics for each model
cat("Standard Regression - MSE:", lm_eval$mse, "R2:", lm_eval$r2, "\n")
cat("SVR (Radial Kernel) - MSE:", svr_radial_eval$mse, "R2:", svr_radial_eval$r2, "\n")
cat("SVR (Linear Kernel) - MSE:", svr_linear_eval$mse, "R2:", svr_linear_eval$r2, "\n")
cat("SVR (Polynomial Kernel) - MSE:", svr_poly_eval$mse, "R2:", svr_poly_eval$r2, "\n")
cat("Decision Tree - MSE:", dt_eval$mse, "R2:", dt_eval$r2, "\n")
cat("Random Forest - MSE:", rf_eval$mse, "R2:", rf_eval$r2, "\n")


# Feature importance for Optimal model - Random Forest
rf_importance <- importance(rf_model)
rf_importance_df <- data.frame(feature = rownames(rf_importance), importance = rf_importance[,1])
rf_importance_df <- rf_importance_df[order(rf_importance_df$importance, decreasing = TRUE),]


# Plot feature importance
p1 <- ggplot(rf_importance_df, aes(x = reorder(feature, importance), y = importance)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  labs(title = "Random Forest Feature Importance", x = "Features", y = "Importance")

# Display plot
print(p1)

#Show a chart of mse vs r2 of all results side by side
# First, let's create a data frame with the results
results_df <- data.frame(
  Model = c("Linear Regression", "SVR Radial", "SVR Linear", "SVR Polynomial", "Decision Tree", "Random Forest"),
  MSE = c(lm_eval$mse, svr_radial_eval$mse, svr_linear_eval$mse, svr_poly_eval$mse, dt_eval$mse, rf_eval$mse),
  R2 = c(lm_eval$r2, svr_radial_eval$r2, svr_linear_eval$r2, svr_poly_eval$r2, dt_eval$r2, rf_eval$r2)
)

# Melt the data frame for easier plotting
results_melted <- melt(results_df, id.vars = "Model")

# Create the bar chart
p2 <- ggplot(results_melted, aes(x = Model, y = value, fill = variable)) +
  geom_bar(stat = "identity", position = position_dodge()) +
  facet_wrap(~ variable, scales = "free_y", nrow = 2) +
  labs(title = "Model Performance Comparison",
       x = "Model", 
       y = "Value") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  scale_fill_brewer(palette = "Set1")

# Display the plot
print(p2)

#prediction for the given inputs using the optimal model - Random Forest
new_data <- data.frame(
  LND_SQFOOT = 11247,
  TOT_LVG_AREA = 4552,
  SPEC_FEAT_VAL = 2105,
  RAIL_DIST = 4871.9,
  OCEAN_DIST = 18507.2,
  WATER_DIST = 375.8,
  CNTR_DIST = 43897.9,
  SUBCNTR_DI = 40115.7,
  HWY_DIST = 41917.1,
  age = 42,
  avno60plus = 0,
  structure_quality = 5,
  month_sold = 8
)

prediction <- predict(rf_model, newdata = new_data)
cat("Predicted house price:", prediction)

