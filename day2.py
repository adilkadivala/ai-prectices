import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


df = pd.DataFrame({
    'name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve'],
    'salary': [70000, 80000, 75000, 90000, 85000],
    'experience': [5, 7, 6, 10, 8]
})


df['salary_in_lakhs'] = df['salary'].apply(lambda x: x/100000)
df['high_salary'] = df['salary'].apply(lambda x: 'Yes' if x > 80000 else 'No')

def experience_level(exp):
    if exp < 5:
        return 'Jounior'
    elif exp < 10:
        return 'Mid-level'
    else:
        return 'Senior'

df['level'] = df['experience'].apply(experience_level)
print(df)


# --- INTERVIEW TOPIC: merge() — joining two datasets ---

employees = pd.DataFrame({
    'employee_id': [1, 2, 3, 4, 5],
    'name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve'],
    'dept_id': [101, 102, 101, 103, 102]
})

departments = pd.DataFrame({
    'dept_id': [101, 102, 103],
    'dept_name': ['HR', 'Engineering', 'Marketing']
})

merged_df = pd.merge(employees,departments, on='dept_id', how='inner')
print(merged_df)
merged_df = pd.merge(employees,departments, on='dept_id', how='left')
print(merged_df)
merged_df = pd.merge(employees,departments, on='dept_id', how='right')
print(merged_df)
merged_df = pd.merge(employees,departments, on='dept_id', how='outer')
print(merged_df)

# --- INTERVIEW TOPIC: pivot_table ---
# Summarize data like an Excel pivot — interviewers love this

sales = pd.DataFrame({
    'city': ['Mumbai', 'Delhi', 'Mumbai', 'Delhi', 'Mumbai'],
    'product': ['A', 'A', 'B', 'B', 'A'],
    'revenue': [100, 150, 200, 130, 120]
})

pivot = sales.pivot_table(values='revenue', index='city', columns='product', aggfunc='sum')
print(pivot)
# Reads like: Mumbai sold 220 of product A, 200 of product B


# --- INTERVIEW TOPIC: value_counts, sort_values, drop_duplicates ---

titanic = pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv')

# Most common passenger classes
print(titanic['Pclass'].value_counts())

# Sort by age
print(titanic.sort_values('Age', ascending=False).head())

# Remove duplicate rows
print("Before:", titanic.shape)
titanic_clean = titanic.drop_duplicates()
print("After:", titanic_clean.shape)

# Drop a column you don't need
titanic_clean = titanic_clean.drop(columns=['Cabin', 'Ticket'])
print(titanic_clean.columns.tolist())


# --- INTERVIEW TOPIC: dtype conversion & string operations ---
# Real datasets have messy types — you'll always need to fix them

titanic['Name_upper'] = titanic['Name'].str.upper()
titanic['Name_length'] = titanic['Name'].str.len()
titanic['Has_Mrs'] = titanic['Name'].str.contains('Mrs')

print(titanic[['Name', 'Name_upper', 'Name_length', 'Has_Mrs']].head())

# Type conversion
titanic['Pclass'] = titanic['Pclass'].astype(str)   # number → string
print(titanic['Pclass'].dtype)



# --- Line chart — showing trends over time ---
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
revenue = [12000, 15000, 13500, 17000, 19000, 22000]

plt.figure(figsize=(10, 5))           # width, height in inches
plt.plot(months, revenue, marker='o', color='steelblue', linewidth=2)
plt.title('Monthly Revenue')
plt.xlabel('Month')
plt.ylabel('Revenue (₹)')
plt.grid(True, alpha=0.3)             # subtle grid lines
plt.tight_layout()
plt.savefig('line_chart.png')         # save to file
plt.show()


# --- Bar chart — comparing categories ---
cities = ['Mumbai', 'Delhi', 'Bangalore', 'Chennai']
avg_salary = [85000, 78000, 92000, 71000]

plt.figure(figsize=(8, 5))
bars = plt.bar(cities, avg_salary, color=['steelblue', 'coral', 'mediumseagreen', 'orange'])
plt.title('Average Salary by City')
plt.ylabel('Salary (₹)')

# Add value labels on top of each bar
for bar, val in zip(bars, avg_salary):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
             f'₹{val:,}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('bar_chart.png')
plt.show()


# --- Histogram — understanding data distribution ---
# You'll use this constantly to understand your AI training data

np.random.seed(42)
salaries = np.random.normal(loc=70000, scale=15000, size=500)

plt.figure(figsize=(8, 5))
plt.hist(salaries, bins=30, color='steelblue', edgecolor='white', alpha=0.8)
plt.title('Salary Distribution')
plt.xlabel('Salary (₹)')
plt.ylabel('Number of People')
plt.axvline(np.mean(salaries), color='red', linestyle='--', label=f'Mean: ₹{np.mean(salaries):,.0f}')
plt.legend()
plt.tight_layout()
plt.savefig('histogram.png')
plt.show()


# --- Subplots — multiple charts in one figure ---
# You'll use this in every EDA (Exploratory Data Analysis) report

titanic = pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv')

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Q1: Did class affect survival?
survival_by_class = titanic.groupby('Pclass')['Survived'].mean() * 100
axes[0, 0].bar(['1st Class', '2nd Class', '3rd Class'],
               survival_by_class.values, color=['gold', 'silver', 'peru'])
axes[0, 0].set_title('Survival Rate by Class (%)')
axes[0, 0].set_ylabel('Survival %')

# Q2: Did gender affect survival?
survival_by_gender = titanic.groupby('Sex')['Survived'].mean() * 100
axes[0, 1].bar(survival_by_gender.index, survival_by_gender.values,
               color=['steelblue', 'coral'])
axes[0, 1].set_title('Survival Rate by Gender (%)')

# Q3: Age distribution of survivors vs non-survivors
survivors = titanic[titanic['Survived'] == 1]['Age'].dropna()
non_survivors = titanic[titanic['Survived'] == 0]['Age'].dropna()
axes[1, 0].hist(survivors, bins=20, alpha=0.6, label='Survived', color='green')
axes[1, 0].hist(non_survivors, bins=20, alpha=0.6, label='Died', color='red')
axes[1, 0].set_title('Age Distribution')
axes[1, 0].legend()

# Q4: Fare vs survival
axes[1, 1].scatter(titanic[titanic['Survived']==1]['Fare'],
                   titanic[titanic['Survived']==1]['Age'].fillna(0),
                   alpha=0.5, color='green', label='Survived')
axes[1, 1].scatter(titanic[titanic['Survived']==0]['Fare'],
                   titanic[titanic['Survived']==0]['Age'].fillna(0),
                   alpha=0.5, color='red', label='Died')
axes[1, 1].set_title('Fare vs Age')
axes[1, 1].legend()

plt.suptitle('Titanic EDA Dashboard', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('titanic_eda.png')
plt.show()