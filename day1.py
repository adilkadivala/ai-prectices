import numpy as np
import pandas as pd
import matplotlib

print("all is good", np.__version__, pd.__version__, matplotlib.__version__)


a = np.array([1, 2, 3])
b = np.array([11, 12, 13])

print(a + b)
print(a * b)
print(a / b)
print(a - b)
print(a ** b)

matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

print(matrix)
print(matrix[0]) # first row
print(matrix[:, 0])  # all rows, first column
print(matrix.shape)
print(matrix.T)
print(matrix.flatten())
print(matrix.flatten(order='F'))  # column-major order
print(matrix.getfield(np.int16))  # view as int16

data = np.array([1,2,3,4,5])   
print("Mean:", np.mean(data))  #avarage
print("Std:", np.std(data))  #how much values deviate from the mean
print("min:", np.min(data))
print("max:", np.max(data))


# This is what "normalizing" data means in AI:

normalized = (data - np.mean(data)) / np.std(data)  
print("Normalized:", normalized)

# Notice values are now centered around 0 — AIs learn better this way

# Random arrays — used everywhere in AI (initializing weights, shuffling data)
np.random.seed(42)   # seed = reproducible results, always set this
random_data = np.random.randn(100)   # 100 values from a normal distribution
print("random_data",random_data[:10])


# mini assignment

def normalize(x):
    return (x - np.mean(x)) / np.std(x)

normalized_data = normalize(random_data)
print("normalized_data", normalized_data[:10])


data = {
    'name':   ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
    'age':    [25, 30, 35, 28, 22],
    'salary': [50000, 70000, 90000, 65000, 45000],
    'city':   ['Mumbai', 'Delhi', 'Bangalore', 'Mumbai', 'Delhi']
}


df = pd.DataFrame(data)
print(df)
print("Shape:", df.shape)
print("Info:", df.info())
print("Describe:", df.describe())
print("Head:", df.head())


# Filtering — selecting subsets of data
mumbai_people = df[df['city'] == 'Mumbai']
print("Mumbai People:", mumbai_people)

high_earners = df[df['salary'] > 60000]
print("High Earners:", high_earners)

# Multiple conditions
senior_mumbai = df[(df['age'] > 25) & (df['city'] == 'Mumbai')]
print("Senior Mumbai People:", senior_mumbai)


groupby_city = df.groupby('city')['salary'].mean()
print("Average Salary by City:", groupby_city)



# Handling missing data — real datasets are always messy
df_messy = df.copy()
df_messy.loc[1, 'salary'] = None    # Bob's salary is missing

print(df_messy, "\nMissing values per column:")
print(df_messy.isnull().sum())      # count missing values per column
df_clean = df_messy.fillna(df_messy['salary'].mean())   # fill with average
print(df_clean)


# Load a real dataset — Pandas can read CSVs from URLs directly
titanic = pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv')

print("Titanic Dataset Shape:", titanic.shape)
print("Titanic Dataset Head:", titanic.head())
print("Missing values:", titanic.isnull().sum())
print("Survived counts:", titanic['Survived'].value_counts())