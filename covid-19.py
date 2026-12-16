# =====================================================
# COVID-19 Data Analysis and Visualization
# Dataset : Our World in Data (OWID) COVID-19 dataset
# Tools   : Pandas, NumPy, Matplotlib, Seaborn, Plotly
#
# Objective:
# 1. Study how COVID-19 cases and deaths changed over time
# 2. Compare different countries and continents
# 3. Check the effect of government rules (stringency index)
# 4. Check the relation between vaccination and deaths
# =====================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

sns.set_style("whitegrid")

# ---------- 1. Load the data ----------
url = "https://covid.ourworldindata.org/data/owid-covid-data.csv"
file_name = "owid-covid-data.csv"

if os.path.exists(file_name):
    df = pd.read_csv(file_name)
else:
    df = pd.read_csv(url)
    df.to_csv(file_name, index=False)   # save a copy so we don't download again

print("Shape of data:", df.shape)
print(df.head())

# ---------- 2. Data cleaning ----------
df["date"] = pd.to_datetime(df["date"])

# keep only the columns we need
cols = ["continent", "location", "date", "total_cases", "new_cases",
        "total_deaths", "new_deaths", "population", "stringency_index",
        "people_fully_vaccinated_per_hundred", "total_deaths_per_million"]
df = df[cols].copy()

# rows without continent are groups like "World" or "Asia", so remove them
df = df.dropna(subset=["continent"])

# sort so that filling values goes in date order
df = df.sort_values(["location", "date"])

# new cases and deaths: missing means no report, so use 0
df["new_cases"] = df["new_cases"].fillna(0)
df["new_deaths"] = df["new_deaths"].fillna(0)

# total cases and deaths: carry the last known value forward for each country
df["total_cases"] = df.groupby("location")["total_cases"].ffill().fillna(0)
df["total_deaths"] = df.groupby("location")["total_deaths"].ffill().fillna(0)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# latest record of every country
latest = df.groupby("location").last().reset_index()

# ---------- 3. Top 10 countries by total cases ----------
top10 = latest.sort_values("total_cases", ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x="total_cases", y="location", data=top10, color="indianred")
plt.title("Top 10 Countries by Total COVID-19 Cases")
plt.xlabel("Total Cases")
plt.ylabel("Country")
plt.tight_layout()
plt.show()

# ---------- 4. Total cases over time (comparison) ----------
countries = ["India", "United States", "Brazil", "United Kingdom"]
subset = df[df["location"].isin(countries)]

plt.figure(figsize=(12, 6))
sns.lineplot(x="date", y="total_cases", hue="location", data=subset)
plt.title("Total COVID-19 Cases Over Time")
plt.xlabel("Date")
plt.ylabel("Total Cases")
plt.grid(True)
plt.show()

# ---------- 5. India: daily cases with 7-day average ----------
india = df[df["location"] == "India"].copy()
india["moving_avg"] = india["new_cases"].rolling(7).mean()

plt.figure(figsize=(12, 6))
plt.plot(india["date"], india["new_cases"], color="lightblue", label="Daily new cases")
plt.plot(india["date"], india["moving_avg"], color="red", label="7-day average")
plt.title("India - Daily New COVID-19 Cases")
plt.xlabel("Date")
plt.ylabel("New Cases")
plt.legend()
plt.grid(True)
plt.show()

# peak day of India
peak_index = india["moving_avg"].idxmax()
peak_date = india.loc[peak_index, "date"].date()
peak_value = int(india.loc[peak_index, "moving_avg"])

# ---------- 6. India: cases in each year ----------
india["year"] = india["date"].dt.year
yearly = india.groupby("year")["new_cases"].sum().reset_index()

plt.figure(figsize=(8, 5))
sns.barplot(x="year", y="new_cases", data=yearly, color="steelblue")
plt.title("India - New Cases in Each Year")
plt.xlabel("Year")
plt.ylabel("New Cases")
plt.show()

# ---------- 7. Death rate of countries ----------
big = latest[latest["total_cases"] > 100000].copy()   # ignore very small countries
big["death_rate"] = (big["total_deaths"] / big["total_cases"]) * 100
top_rate = big.sort_values("death_rate", ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x="death_rate", y="location", data=top_rate, color="navy")
plt.title("Top 10 Countries by Death Rate (%) (cases > 100000)")
plt.xlabel("Death Rate (%)")
plt.ylabel("Country")
plt.tight_layout()
plt.show()

# ---------- 8. Cases by continent ----------
continent_cases = latest.groupby("continent")["total_cases"].sum()

plt.figure(figsize=(7, 7))
plt.pie(continent_cases, labels=continent_cases.index, autopct="%1.1f%%")
plt.title("Share of Total Cases by Continent")
plt.show()

# ---------- 9. Government interventions (stringency index) ----------
# stringency index tells how strict the government rules were (0 to 100)
india["cases_avg"] = india["new_cases"].rolling(7).mean()

fig, ax1 = plt.subplots(figsize=(12, 6))
ax1.plot(india["date"], india["cases_avg"], color="red")
ax1.set_xlabel("Date")
ax1.set_ylabel("New cases (7-day avg)", color="red")

ax2 = ax1.twinx()
ax2.plot(india["date"], india["stringency_index"], color="green")
ax2.set_ylabel("Stringency Index", color="green")

plt.title("India - Cases vs Government Stringency")
plt.show()

# correlation between rules and cases
stringency_corr = india[["stringency_index", "cases_avg"]].corr().iloc[0, 1]
print("\nCorrelation between stringency and cases in India:", round(stringency_corr, 2))

# ---------- 10. Vaccination vs deaths ----------
vacc = latest[["location", "continent",
               "people_fully_vaccinated_per_hundred",
               "total_deaths_per_million"]].dropna()

plt.figure(figsize=(10, 6))
sns.scatterplot(x="people_fully_vaccinated_per_hundred",
                y="total_deaths_per_million",
                hue="continent", data=vacc)
plt.title("Vaccination vs Deaths per Million")
plt.xlabel("People fully vaccinated (per 100)")
plt.ylabel("Total deaths per million")
plt.show()

vacc_corr = vacc["people_fully_vaccinated_per_hundred"].corr(vacc["total_deaths_per_million"])
print("Correlation between vaccination and deaths per million:", round(vacc_corr, 2))

# ---------- 11. Correlation heatmap ----------
corr_data = big[["total_cases", "total_deaths", "population", "death_rate"]]

plt.figure(figsize=(7, 5))
sns.heatmap(corr_data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ---------- 12. Interactive chart using Plotly ----------
fig = px.line(subset, x="date", y="new_cases", color="location",
              title="Daily New Cases (Interactive)")
fig.show()

# ---------- 13. Conclusion ----------
top_country = top10.iloc[0]["location"]
top_cases = int(top10.iloc[0]["total_cases"])
highest_rate_country = top_rate.iloc[0]["location"]
highest_rate = round(top_rate.iloc[0]["death_rate"], 2)

print("\n================ CONCLUSION ================")
print("1.", top_country, "had the highest total cases:", top_cases)
print("2. India's highest 7-day average was", peak_value, "cases on", peak_date)
print("3. Among countries with over 100000 cases,", highest_rate_country,
      "had the highest death rate:", highest_rate, "%")
print("4. Correlation between stringency and cases in India:", round(stringency_corr, 2))
print("5. Correlation between vaccination and deaths per million:", round(vacc_corr, 2))
print("6. Cases came in waves, which we can see in the 7-day average graph.")