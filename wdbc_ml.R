# load the dataset from wdbc data set kaggle
library(rio)
wdbc_data <- import("C:/Users/user/Downloads/data.csv")

# import tidyverse 
library(tidyverse)
glimpse(wdbc_data)

# removing col (v33)
wdbc_data <- wdbc_data |> 
  select(!(c(id, V33)))

glimpse(wdbc_data) # good unwanted col (id and V33) has gone. 

# noticing incosistent col like `concave points_mean`, `concave points_se` and others
library(janitor)
wdbc_data <- wdbc_data |> 
  clean_names()

glimpse(wdbc_data) # good all the colum are consistent now. 

# flag out missing data 
library(skimr)
skim(wdbc_data) # see me smilling, no missing value. 
# let's check
sum(is.na(wdbc_data)) # zero missing value. good dataset. 

# now factorise diagnosis col it needs to be in a factor 
wdbc_data$diagnosis <- factor(wdbc_data$diagnosis, levels = c ("B", "M"),
                              labels = c("Benign", "Malignant")) 

table(wdbc_data$diagnosis)
round(prop.table(table(wdbc_data$diagnosis)) *100, digits = 1)

# summary(wdbc_data)
# normalization 
normalize <- function(x) {
  return((x - min(x)) / (max(x) - min(x)))
}

# apply normalisation into our dataset using lappy syntax
wdbc_n <- as.data.frame(lapply(wdbc_data[2 : 31], normalize))

summary(wdbc_n[2:5]) # good our dataset has been normalized. 

# data preparation 
# group data into train and test 

wdbc_train <- wdbc_n[1:469, ]
wdbc_test <- wdbc_n[470:569, ]

glimpse(wdbc_test)
glimpse(wdbc_train)

wdbc_train_label <- wdbc_data[1:469, 1]
wdbc_test_label <- wdbc_data[470:569, 1]

# training model on the  data using k-nn
# fomular (p <- k-nn (train, test, class, k))
library(class)

wdbc_prediction <- knn(train = wdbc_train, test = wdbc_test, cl = wdbc_train_label, k = 21)

# evaluating the model performace
# install.packages("gmodels")
library(gmodels)

CrossTable(x = wdbc_test_label, y = wdbc_prediction, prop.chisq = FALSE)

# End of the project.
