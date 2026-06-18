import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#read data
df=pd.read_csv("titanic.csv")
print(df.head())
df.info()
print(df.describe())
print(df.isnull().sum())

df["Age"]=df["Age"].fillna(df["Age"].mean())
df["Embarked"]=df["Embarked"].fillna(df["Embarked"].mode()[0])
df.drop("Cabin",axis=1,inplace=True)

print(df.isnull().sum())
print(df["Survived"].value_counts())

sns.countplot(x='Survived',data=df)
plt.title("Survival count")
plt.xlabel("Survived")
plt.ylabel("Count")
plt.show()

sns.countplot(x="Sex",hue="Survived",data=df)
plt.title("Survival count for Male and Female")
plt.xlabel("Sex")
plt.ylabel("Count")
plt.show()

sns.histplot(df["Age"],bins=20,kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("count")
plt.show()

df["Sex"] = df["Sex"].map(
{
    "male":0,

    "female":1
})
corr = df[
[
"Survived",

"Pclass",

"Sex",

"Age",

"Fare"

]
].corr()
plt.figure(figsize=(10,6))
sns.heatmap(corr,annot=True,cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

print("\n===== Key Insights =====")

print(
"""
1. Female passengers had a higher survival rate.

2. First class passengers survived more often.

3. Most passengers were between 20-40 years old.

4. Age had a weak correlation with survival.

5. Fare had a positive influence on survival.
"""
)