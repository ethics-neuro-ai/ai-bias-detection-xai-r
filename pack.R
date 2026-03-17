# %% 
# ===============================
# 1. Load Libraries
# ===============================
print("=== 1. Loading Packages ===")
library(randomForest)
library(caret)
library(iml)
library(dplyr)
library(ggplot2)
print("Packages loaded successfully!")

# %%
# ===============================
# 2. Load Dataset
# ===============================
print("=== 2. Loading Dataset ===")
data <- read.csv("adult_income.csv")
print("Dataset loaded successfully!")
print("First 6 rows:")
print(head(data))

# Trim column names if needed
colnames(data) <- trimws(colnames(data))

# Convert relevant columns to factors
data$workclass <- as.factor(data$workclass)
data$education <- as.factor(data$education)
data$gender <- as.factor(data$gender)
data$race <- as.factor(data$race)

# Convert target to factor for classification
data$income <- as.factor(ifelse(data$income == ">50K", 1, 0))
print("Dataset preprocessing complete.")
print(str(data))

# %%
# ===============================
# 3. Split Data
# ===============================
print("=== 3. Splitting Data ===")
set.seed(123)
train_index <- createDataPartition(data$income, p=0.7, list=FALSE)
train <- data[train_index, ]
test <- data[-train_index, ]

print("Training set size:")
print(nrow(train))
print("Test set size:")
print(nrow(test))

# %%
# ===============================
# 4. Train Random Forest
# ===============================
print("=== 4. Training Random Forest ===")
# Optional: hyperparameter tuning example:
# tuneGrid <- expand.grid(mtry = c(2,3,4))
# rf_model <- train(income ~ age + workclass + education + gender + race + hours_per_week,
#                   data=train, method="rf", tuneGrid=tuneGrid)
rf_model <- randomForest(
  income ~ age + workclass + education + gender + race + hours_per_week,
  data = train,
  ntree = 100
)
print("Random Forest trained successfully!")

# %%
# ===============================
# 5. Predictions
# ===============================
print("=== 5. Making Predictions ===")
pred <- predict(rf_model, test)
test$pred <- pred
print("First 10 predictions:")
print(pred[1:10])

write.csv(test, "test_predictions.csv", row.names = FALSE)
print("Saved test_predictions.csv")

# %%
# ===============================
# 6. Test Accuracy
# ===============================
print("=== 6. Test Accuracy ===")
accuracy <- mean(pred == test$income)
print(paste("Test Accuracy:", round(accuracy, 4)))

# %%
# ===============================
# 7. Bias Analysis
# ===============================
print("=== 7. Bias Analysis ===")

# Gender bias
gender_bias <- test %>%
  group_by(gender) %>%
  summarise(
    accuracy = mean(pred == income),
    positive_rate = mean(as.numeric(as.character(pred)) == 1)
  )
print("Gender Bias:")
print(gender_bias)
write.csv(gender_bias, "gender_bias.csv", row.names = FALSE)
print("Saved gender_bias.csv")

# Race bias
race_bias <- test %>%
  group_by(race) %>%
  summarise(
    accuracy = mean(pred == income),
    positive_rate = mean(as.numeric(as.character(pred)) == 1)
  )
print("Race Bias:")
print(race_bias)
write.csv(race_bias, "race_bias.csv", row.names = FALSE)
print("Saved race_bias.csv")

# %%
# ===============================
# 8. Bias Plots
# ===============================
print("=== 8. Bias Bar Charts ===")

# Gender bias plot
png("gender_bias_plot.png", width = 800, height = 600)
ggplot(gender_bias, aes(x=gender, y=positive_rate, fill=gender)) +
  geom_bar(stat="identity") +
  ylim(0,1) +
  labs(title="Positive Prediction Rate by Gender", y="Positive Rate") +
  theme_minimal()
dev.off()
print("Saved gender_bias_plot.png")

# Race bias plot
png("race_bias_plot.png", width = 800, height = 600)
ggplot(race_bias, aes(x=race, y=positive_rate, fill=race)) +
  geom_bar(stat="identity") +
  ylim(0,1) +
  labs(title="Positive Prediction Rate by Race", y="Positive Rate") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle=45, hjust=1))
dev.off()
print("Saved race_bias_plot.png")

# %%
# ===============================
# 9. Feature Importance
# ===============================
print("=== 9. Feature Importance ===")
importance_values <- importance(rf_model)
print(importance_values)
write.csv(importance_values, "feature_importance.csv")
print("Saved feature_importance.csv")

png("feature_importance.png", width = 800, height = 600)
varImpPlot(rf_model)
dev.off()
print("Saved feature_importance.png")

# %%
# ===============================
# 10. SHAP Analysis
# ===============================
print("=== 10. SHAP Explanation ===")
features <- test[, c("age","workclass","education","gender","race","hours_per_week")]

predictor <- Predictor$new(
  rf_model,
  data = features,
  y = test$income,
  type = "prob"
)
print("Predictor object created.")

# SHAP for first row
shap <- Shapley$new(predictor, x.interest = features[1, ])
png("shap_row1.png", width = 800, height = 600)
plot(shap)
dev.off()
print("Saved shap_row1.png")

# SHAP for first 5 rows
for(i in 1:5){
  print(paste("SHAP for row", i))
  shap_i <- Shapley$new(predictor, x.interest = features[i, ])
  png(paste0("shap_row", i, ".png"), width = 800, height = 600)
  plot(shap_i)
  dev.off()
  print(paste("Saved shap_row", i, ".png", sep=""))
}

# %%
# ===============================
# 11. Partial Dependence Plots (Global XAI)
# ===============================
print("=== 11. Partial Dependence Plots ===")

top_features <- rownames(importance_values)[order(importance_values[,1], decreasing = TRUE)][1:3]

for(f in top_features){
  print(paste("Partial Dependence for:", f))
  pd <- FeatureEffect$new(predictor, feature = f, method = "pdp")
  png(paste0("partial_dependence_", f, ".png"), width = 800, height = 600)
  plot(pd)
  dev.off()
  print(paste("Saved partial_dependence_", f, ".png", sep=""))
}

# %%
# ===============================
# 12. Save Summary Report
# ===============================
sink("summary_report.txt")
cat("=== Test Accuracy ===\n")
cat(round(accuracy,4), "\n\n")
cat("=== Gender Bias ===\n")
print(gender_bias)
cat("\n=== Race Bias ===\n")
print(race_bias)
cat("\n=== Feature Importance ===\n")
print(importance_values)
cat("\n=== Top Features for Partial Dependence ===\n")
print(top_features)
sink()
print("Saved summary_report.txt")