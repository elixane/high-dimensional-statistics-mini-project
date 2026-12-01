## Ridge vs lasso vs elastic net for 1-hour-ahead forecasting of turbine T01 power

library(glmnet)
library(pheatmap)
library(grid)
library(readr)

set.seed(1)

# Set parameters
rated_power <- 2050 

n_grid <- c(48, 72, 120, 168)   
n_main <- 72  # main analysis
 
k_folds <- 5  # blocked CV folds

alphas <- c(0.25, 0.5, 0.75) # elastic net mixing grid 

# Load data and check data
data_file <- "data/design_matrix.csv"    # path to the file 
design_matrix <- read_csv(data_file, show_col_types = FALSE)
data <- as.data.frame(design_matrix)

names(data)[1:5]   
dim(data)          
class(data$time)  
sum(is.na(data))  

# Change time columns from text to date-time
data$time <- as.POSIXct(data$time, tz = "UTC")
data$target_time <- as.POSIXct(data$target_time, tz = "UTC")

# Make sure time data is in order with no duplicates
data <- data[order(data$time), ]
stopifnot(!anyDuplicated(data$time))

# Set predictor matrix and target variable
pred_names <- setdiff(names(data), c("time", "target_time", "y"))
X <- as.matrix(data[, pred_names])
y <- data$y
p <- ncol(X)

# Check for missing values in X, and that y lies in [0,1]
stopifnot(!anyNA(X), !anyNA(y), all(y >= 0 & y <= 1))

# Check N, p, p/n
cat(sprintf("N = %d rows, p = %d predictors\n", nrow(X), p))
cat("p/n for each window size:", round(p / n_grid, 2), "\n")

# Exploratory plots
plot(data$T01_wind_speed_lag0, data$T01_power_kw_lag0 / rated_power,
     pch = 16, cex = 0.5, xlab = "T01 wind speed (m/s)",
     ylab = "(T01 power) / rated power", main = "Power curve, March 2023")

ws <- grep("_wind_speed_lag0$", pred_names, value = TRUE)
cm <- cor(X[, ws])
rownames(cm) <- colnames(cm) <- sub("_wind_speed_lag0", "", ws)
heatmap(cm, Rowv = NA, Colv = NA, symm = TRUE, scale = "none", main = "Correlation of hourly wind speed")

# Construct blocked folds
make_blocked_folds <- function(m, K) {
  fold <- numeric(m)
  for (i in 1:m) {
    fold[i] <- ceiling(i * K / m)  # consecutive rows get the same fold number
  }
  return(fold)
}

# Construct random folds
make_random_folds <- function(m, K) {
  fold <- rep(1:K, length.out = m)  
  fold <- sample(fold)  # shuffle
  return(fold)
}


# Fit cv.glmnet for each alpha on the same folds, keep the alpha with the lowest CV error
fit_cv <- function(x, y, alpha_values, folds) {
  best_error <- Inf
  for (a in alpha_values) {
    cv <- cv.glmnet(x, y, alpha = a, foldid = folds)
    this_error <- min(cv$cvm)
    if (this_error < best_error) {
      best_error <- this_error
      best_cv <- cv
      best_alpha <- a
    }
  }
  return(list(cv = best_cv, alpha = best_alpha))
}

rmse <- function(errors) sqrt(mean(errors^2))
mae  <- function(errors) mean(abs(errors))

# Correct values outside [0,1] range
clip01 <- function(v) pmin(1, pmax(0, v)) 

model_names <- c("ridge", "lasso", "enet", "lasso_rcv")
model_alphas <- list(ridge = 0, lasso = 1, enet = alphas, lasso_rcv = 1)
model_blocked <- c(ridge = TRUE, lasso = TRUE, enet = TRUE, lasso_rcv = FALSE) # does model use blocked folds

# Test days
t0 <- min(data$time) + max(n_grid) * 3600 # earliest time at which largest window (n=168) has enough history
first_day <- as.POSIXct(trunc(t0, "days"), tz = "UTC")

if (first_day < t0) {
  first_day <- first_day + 24 * 3600
}
last_day <- as.POSIXct(trunc(max(data$time), "days"), tz = "UTC")
test_days <- seq(first_day, last_day, by = "day")
cat("Test days:", length(test_days), "\n")


# Persistance benchmark
persistence_all <- clip01(data$T01_power_kw_lag0 / rated_power)

min_frac <- 0.75  # skip a window with < 75% of n usable rows

results <- data.frame()   # all forecasts
info <- data.frame()   # one row per window and model

# One matrix per (n, model): each row is one window, each column one predictor (1 = selected)
selected <- list()
for (n in n_grid) {
  for (m in model_names) {
    selected[[paste(n, m)]] <- matrix(NA, nrow = 0, ncol = p)
  }
}

for (n in n_grid) {
  for (d in 1:length(test_days)) {
    day <- test_days[d]
    
    # Rows in the training window and rows on the test day
    train_rows <- which(data$time >= day - n * 3600 & data$time < day)
    test_rows  <- which(data$time >= day & data$time < day + 24 * 3600)
    
    if (length(test_rows) == 0) next
    if (length(train_rows) < min_frac * n) next
    
    x_train <- X[train_rows, , drop = FALSE]
    y_train <- y[train_rows]
    x_test  <- X[test_rows, , drop = FALSE]
    
    # Drop predictors that are constant within this window
    keep <- rep(TRUE, p)
    for (j in 1:p) {
      if (sd(x_train[, j]) == 0) keep[j] <- FALSE
    }
    x_train <- x_train[, keep, drop = FALSE]
    x_test  <- x_test[, keep, drop = FALSE]
    
    folds_blocked <- make_blocked_folds(length(train_rows), k_folds)
    folds_random  <- make_random_folds(length(train_rows), k_folds)
    
    out <- data.frame(n = n, time = data$time[test_rows], y = y[test_rows],
                      persistence = persistence_all[test_rows])
    
    for (m in model_names) {
      if (model_blocked[m]) {
        folds <- folds_blocked
      } else {
        folds <- folds_random
      }
      fit <- fit_cv(x_train, y_train, model_alphas[[m]], folds)
      
      # Forecasts for both lambda choices, clipped to [0, 1]
      pred_min <- as.numeric(predict(fit$cv, newx = x_test, s = "lambda.min"))
      pred_1se <- as.numeric(predict(fit$cv, newx = x_test, s = "lambda.1se"))
      out[[paste0(m, "_min")]] <- clip01(pred_min)
      out[[paste0(m, "_1se")]] <- clip01(pred_1se)
      
      # Find which predictors have non-zero coefficients at lambda.min
      coefs  <- as.matrix(coef(fit$cv, s = "lambda.min"))
      b <- coefs[-1, 1]       # remove the intercept
      full_b <- rep(0, p)
      full_b[keep] <- b      # add back on the full set of p predictors
      key <- paste(n, m)
      selected[[key]] <- rbind(selected[[key]], as.numeric(full_b != 0))
      
      new_info <- data.frame(n = n, day = day, model = m,
                             n_train = length(train_rows), alpha = fit$alpha,
                             lambda_min = fit$cv$lambda.min,
                             lambda_1se = fit$cv$lambda.1se,
                             n_sel = sum(b != 0))
      info <- rbind(info, new_info)
    }
    results <- rbind(results, out)
  }
  cat("finished n =", n, "\n")
}

# Keep only days for which every window length produced forecasts
results$day <- format(results$time, "%Y-%m-%d")
common_days <- unique(results$day[results$n == n_grid[1]])
for (n in n_grid[-1]) {
  common_days <- intersect(common_days, unique(results$day[results$n == n]))
}
results <- results[results$day %in% common_days, ]

pred_cols <- setdiff(names(results), c("n", "time", "y", "day"))
cat("Forecasts per window size:", nrow(results) / length(n_grid), "\n")

# Metrics: RMSE, MAE, skill vs persistence
metrics <- data.frame()
for (n in n_grid) {
  d_n <- results[results$n == n, ]
  for (m in pred_cols) {
    err <- d_n$y - d_n[[m]]
    new_row <- data.frame(n = n, p_over_n = p / n, model = m,
                          RMSE = rmse(err), MAE = mae(err))
    metrics <- rbind(metrics, new_row)
  }
}

metrics$skill <- NA
for (n in n_grid) {
  rows <- metrics$n == n
  pers_rmse <- metrics$RMSE[rows & metrics$model == "persistence"]
  metrics$skill[rows] <- 1 - metrics$RMSE[rows] / pers_rmse
}
print(metrics[order(metrics$n, metrics$RMSE), ], digits = 3, row.names = FALSE)

# Day-by-day comparison (main window) 
main <- results[results$n == n_main, ]
cols <- c("persistence", "ridge_min", "lasso_min", "enet_min")
days <- sort(unique(main$day))

daily <- matrix(NA, nrow = length(days), ncol = length(cols),
                dimnames = list(days, cols))
for (i in 1:length(days)) {
  rows <- main$day == days[i]
  for (m in cols) {
    daily[i, m] <- rmse(main$y[rows] - main[[m]][rows])
  }
}

proportion_beating_pers <- c()
for (m in c("ridge_min", "lasso_min", "enet_min")) {
  beats <- daily[, m] < daily[, "persistence"]   # TRUE on days the model is better
  proportion_beating_pers[m] <- mean(beats)
}
cat("\nProportion of days beating persistence (n =", n_main, "):\n")
print(round(proportion_beating_pers, 2))

boxplot(daily, ylab = "Daily RMSE", main = paste("Daily test RMSE, n =", n_main))

lim <- range(daily[, c("persistence", "lasso_min")])
plot(daily[, "persistence"], daily[, "lasso_min"], pch = 16, xlim = lim, ylim = lim,
     xlab = "Persistence daily RMSE", ylab = "Lasso daily RMSE")
abline(0, 1, lty = 3)

lim <- range(daily[, c("persistence", "ridge_min")])
plot(daily[, "persistence"], daily[, "ridge_min"], pch = 16, xlim = lim, ylim = lim,
     xlab = "Persistence daily RMSE", ylab = "Ridge daily RMSE")
abline(0, 1, lty = 3)

lim <- range(daily[, c("persistence", "enet_min")])
plot(daily[, "persistence"], daily[, "enet_min"], pch = 16, xlim = lim, ylim = lim,
     xlab = "Persistence daily RMSE", ylab = "Elastic Net daily RMSE")
abline(0, 1, lty = 3)

# Effect of p/n 
old_par <- par(mgp = c(2, 0.7, 0), mar = c(3.5, 3.5, 1, 1))

plot_models <- c("ridge_min", "lasso_min", "enet_min")
mm <- metrics[metrics$model %in% plot_models, ]
pers <- mean(metrics$RMSE[metrics$model == "persistence"])

plot(range(mm$p_over_n), range(c(mm$RMSE, pers)), type = "n",
     xlab = expression(p / n), ylab = "Test RMSE",
     xaxt = "n")
axis(1, at = round(p / n_grid, 1))

for (i in 1:length(plot_models)) {
  one <- mm[mm$model == plot_models[i], ]
  one <- one[order(one$p_over_n), ]
  lines(one$p_over_n, one$RMSE, type = "b", pch = i, lty = i)
}
abline(h = pers, lty = 3)
legend("topleft", c("ridge", "lasso", "elastic net", "persistence"),
       pch = c(1:3, NA), lty = c(1:3, 3), bty = "n")

par(old_par)

# Describe each predictor: turbine, signal, lag (NA if it is an hour-of-day term)
turbine <- rep(NA, p)
signal <- rep(NA, p)
lag_hours <- rep(NA, p)
for (j in 1:p) {
  name <- pred_names[j]
  if (grepl("_lag", name)) {
    parts <- strsplit(name, "_lag")[[1]]   # e.g. "T01_wind_speed" and "0"
    lag_hours[j] <- as.numeric(parts[2])
    turbine[j] <- substr(parts[1], 1, 3)   # "T01"
    signal[j] <- substr(parts[1], 5, nchar(parts[1]))  # remove "T01_"
  }
}

# Average number of selected signals in each turbine x lag cell
selection_by_cell <- function(model, n = n_main) {
  freq <- colMeans(selected[[paste(n, model)]])    # selection frequency of each predictor
  turbines <- sort(unique(turbine[!is.na(turbine)]))
  lags <- sort(unique(lag_hours[!is.na(lag_hours)]))
  cell <- matrix(0, nrow = length(turbines), ncol = length(lags),
                 dimnames = list(turbines, lags))
  for (j in 1:p) {
    if (!is.na(lag_hours[j])) {
      r <- turbine[j]
      k <- as.character(lag_hours[j])
      cell[r, k] <- cell[r, k] + freq[j]
    }
  }
  return(cell)
}

for (m in c("lasso", "enet")) {
  ph <- pheatmap(selection_by_cell(m), cluster_rows = FALSE, cluster_cols = FALSE,
                 scale = "none", color = hcl.colors(20, "Blues", rev = TRUE),
                 main = paste("Mean signals selected:", m, ", n =", n_main),
                 angle_col = 0, fontsize = 11, border_color = NA, silent = TRUE)
  grid.newpage()
  
  # Draw the heatmap in a smaller box, shifted up and right to leave room for the labels
  pushViewport(viewport(x = 0.55, y = 0.55, width = 0.85, height = 0.85))
  grid.draw(ph$gtable)
  popViewport()
  
  # Axis titles
  grid.text("lag k (hours)", x = 0.55, y = 0.1)
  grid.text("turbine", x = 0.1, y = 0.55, rot = 90)
}

# Proportion of signals from lag 0
for (m in c("lasso", "enet")) {
  freq <- colMeans(selected[[paste(n_main, m)]])
  cat(m, ": share at lag 0 =",
      round(sum(freq[which(lag_hours == 0)]) / sum(freq[!is.na(lag_hours)]), 2), "\n")
}


# Selection frequency by signal type (lasso, summed over turbines and lags)
freq <- colMeans(selected[[paste(n_main, "lasso")]])
signal_types <- unique(signal[!is.na(signal)])
signal_freq <- numeric(length(signal_types))
names(signal_freq) <- signal_types
for (s in signal_types) {
  signal_freq[s] <- sum(freq[which(signal == s)])
}
cat("\nSelection frequency by signal type (lasso):\n")
print(round(sort(signal_freq, decreasing = TRUE), 2))

# Largest number of predicted selected vs training rows (lasso, elastic net)
cat("\nNumber of predictors selected vs training rows:\n")
check <- data.frame()
for (n in n_grid) {
  for (m in c("lasso", "enet")) {
    rows <- info$n == n & info$model == m
    check <- rbind(check, data.frame(n = n, model = m,
                                     max_n_sel = max(info$n_sel[rows]),
                                     max_n_train = max(info$n_train[rows])))
  }
}
print(check)

# How often each alpha was chosen (elastic net)
cat("\nChosen elastic-net alpha (n =", n_main, "):\n")
print(table(info$alpha[info$model == "enet" & info$n == n_main]))

# Blocked vs random CV analysis (lasso)
cat("\nBlocked vs random CV for the lasso:\n")
compare <- data.frame()
for (n in n_grid) {
  for (m in c("lasso", "lasso_rcv")) {
    rows <- info$n == n & info$model == m
    compare <- rbind(compare, data.frame(n = n, model = m,
                                         mean_lambda_min = mean(info$lambda_min[rows]),
                                         mean_n_sel = mean(info$n_sel[rows])))
  }
}
print(compare)
print(metrics[metrics$model %in% c("lasso_min", "lasso_rcv_min"),
              c("n", "model", "RMSE", "MAE")], digits = 3, row.names = FALSE)


# Regularisation paths and CV curves (one window) 

# Choose the middle test day, so the example window is not at the start or end of the data
day <- test_days[ceiling(length(test_days) / 2)]

# Rows in the training window (the n_main hours before midnight of that day)
train_rows <- which(data$time >= day - n_main * 3600 & data$time < day)
x_win <- X[train_rows, ]
y_win <- y[train_rows]

# Drop predictors that are constant in this window (like in the main loop)
keep <- rep(TRUE, p)
for (j in 1:p) {
  if (sd(x_win[, j]) == 0) keep[j] <- FALSE
}
x_win <- x_win[, keep]

# Blocked CV folds
folds <- make_blocked_folds(length(train_rows), k_folds)
alpha_values <- c(0, 0.5, 1)
labels <- c("ridge", "elastic net (0.5)", "lasso")

old_par <- par(mfrow = c(2, 3))
for (i in 1:3) {
  plot(glmnet(x_win, y_win, alpha = alpha_values[i]), xvar = "lambda", label = FALSE)
  title(main = labels[i], line = 2.5)
}
for (i in 1:3) {
  plot(cv.glmnet(x_win, y_win, alpha = alpha_values[i], foldid = folds))
  title(main = labels[i], line = 2.5)
}
par(old_par)

# Find which predictor is the first line in the lasso regularisation path
fit <- glmnet(x_win, y_win, alpha = 1)
k <- which(fit$df > 0)[1]   # first lambda with a non-zero coefficient
b <- as.matrix(coef(fit))[, k]
names(b)[b != 0 & names(b) != "(Intercept)"]

