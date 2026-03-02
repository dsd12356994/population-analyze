import numpy as np  
import pandas as pd  
import matplotlib.pyplot as plt  
from scipy.optimize import curve_fit  

# Load the population data from the CSV file, setting the first row as the header  
population_data = pd.read_csv(r"E:\Project\1population_data.csv", header=0)

# Filter for the four Asian Tiger countries  
asian_tigers = ['Hong Kong', 'Singapore', 'South Korea', 'Taiwan']
population_data = population_data[population_data['Country Name'].isin(asian_tigers)]

# Transpose the DataFrame to have years as a column and countries as rows  
transposed_data = population_data.set_index('Country Name').T

# Define the models  
def exponential_growth(t, P0, r):
    return P0 * np.exp(r * t)

def polynomial_model(t, a, b, c):
    return a * t**2 + b * t + c

def gompertz(t, K, A, r):
    return K * np.exp(-A * np.exp(-r * t))

# Set up the figure for subplots  
plt.figure(figsize=(15, 10))

# Loop through each country to fit and plot models  
for i, country in enumerate(asian_tigers):
    # Extract population data for the country  
    country_data = transposed_data[country]
    years = country_data.index.astype(int)
    population_values = country_data.values

    # Fit models  
    t = years - years[0]  # Normalize years  
    popt_exp, _ = curve_fit(exponential_growth, t, population_values, p0=[population_values[0], 0.01])
    popt_poly, _ = curve_fit(polynomial_model, t, population_values)
    popt_gom, _ = curve_fit(gompertz, t, population_values, p0=[population_values.max(), 0.1, 0.03])

    # Predict future population for the next 30 years  
    extended_years = np.arange(years[0], years[-1] + 31)
    exp_pred = exponential_growth(extended_years - years[0], *popt_exp)
    poly_pred = polynomial_model(extended_years - years[0], *popt_poly)
    gompertz_pred = gompertz(extended_years - years[0], *popt_gom)

    # Create subplot  
    plt.subplot(2, 2, i + 1)
    plt.scatter(years, population_values, label='Real Data', color='blue')
    plt.plot(extended_years, exp_pred, label='Exponential Model', color='orange')
    plt.plot(extended_years, poly_pred, label='Polynomial Model', color='green')
    plt.plot(extended_years, gompertz_pred, label='Gompertz Model', color='red')
    plt.title(f'Population Growth in {country}')
    plt.xlabel('Year')
    plt.ylabel('Population')
    plt.xticks(np.arange(years[0], years[-1] + 31, 5))
    plt.legend()
    plt.grid()

# Adjust layout and show plots  
plt.tight_layout()
plt.show()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the population data from the specified path
data = pd.read_csv(r"E:\Project\population_data.csv", header=0, index_col='Country Name')

def comparative_analysis(asian_tigers_data, world_data):
    """Compare population growth trends between Asian Tigers and another region using dual y-axes."""
    fig, ax1 = plt.subplots(figsize=(12, 8))
    
    # Plot for Asian Tigers on the first y-axis
    for country, data in asian_tigers_data.items():
        ax1.plot(data['Year'], data['Population'], label=f'{country} (Asian Tigers)', linestyle='--')
    
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Population (Asian Tigers)')
    ax1.legend(loc='upper left')
    ax1.grid()

    # Create a second y-axis
    ax2 = ax1.twinx()
    
    # Plot for the world on the second y-axis
    ax2.plot(world_data['Year'], world_data['Population'], label='World', color='red', linewidth=2)
    ax2.set_ylabel('Population (World)')
    ax2.legend(loc='upper right')

    plt.title('Comparative Analysis of Population Growth with Dual Y-Axes')
    plt.show()

# Prepare data for Asian Tigers
asian_tigers_data = {
    'Hong Kong': {'Year': np.arange(1960, 2024), 'Population': data.loc['Hong Kong'].values},
    'Singapore': {'Year': np.arange(1960, 2024), 'Population': data.loc['Singapore'].values},
    'South Korea': {'Year': np.arange(1960, 2024), 'Population': data.loc['South Korea'].values},
    'Taiwan': {'Year': np.arange(1960, 2024), 'Population': data.loc['Taiwan'].values},
}
# Prepare data for the world
world_data = {
    'Year': np.arange(1960, 2024),
    'Population': data.loc['World'].values
}

# Call the function with the correct data
comparative_analysis(asian_tigers_data, world_data)
import numpy as np  
import pandas as pd  
import matplotlib.pyplot as plt  
from sklearn.model_selection import train_test_split  
from sklearn.linear_model import LinearRegression  
from sklearn.metrics import mean_squared_error

class AIPopulationTrendPrediction:
    def __init__(self, initial_population, growth_rate, carrying_capacity, time):
        self.initial_population = initial_population  
        self.growth_rate = growth_rate  
        self.carrying_capacity = carrying_capacity  
        self.time = time  
        self.population_data = None

    def logistic_growth(self):
        t = np.linspace(0, self.time, num=100)
        population = (self.carrying_capacity * self.initial_population * np.exp(self.growth_rate * t)) / \
                     (self.carrying_capacity + self.initial_population * (np.exp(self.growth_rate * t) - 1))
        self.population_data = pd.DataFrame({'Time': t, 'Population': population})
        return self.population_data

    def predict_population_trend(self):
        if self.population_data is None:
            raise ValueError("Population data not generated. Please run the logistic growth model first.")

        # Prepare the data for training  
        X = self.population_data['Time'].values.reshape(-1, 1)
        y = self.population_data['Population'].values + np.random.normal(0, 5, len(self.population_data))  # Adding noise to simulate cultural influence

        # Train a Linear Regression model  
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Make predictions  
        predictions = model.predict(X_test)
        mse = mean_squared_error(y_test, predictions)

        # Plotting the results  
        plt.scatter(X_test, y_test, color='blue', label='Actual Data')
        plt.scatter(X_test, predictions, color='red', label='Predicted Data')
        plt.plot(X, model.predict(X), color='green', label='Model Fit')
        plt.title(f'Population Trend Prediction (MSE: {mse:.2f})')
        plt.xlabel('Time')
        plt.ylabel('Population Size')
        plt.legend()
        plt.grid()
        plt.show()

if __name__ == "__main__":
    initial_population = 20000000  
    growth_rate = 0.3  
    carrying_capacity = 75000000  
    time = 20

    ai_model = AIPopulationTrendPrediction(initial_population, growth_rate, carrying_capacity, time)
    ai_model.logistic_growth()
    ai_model.predict_population_trend()
import numpy as np  
import matplotlib.pyplot as plt  

class PopulationGrowth:  
    def __init__(self, initial_population, growth_rate, carrying_capacity, time):  
        self.initial_population = initial_population  
        self.growth_rate = growth_rate  
        self.carrying_capacity = carrying_capacity  
        self.time = time  

    def logistic_growth(self):  
        t = np.linspace(0, self.time, num=100)  
        population = (self.carrying_capacity * self.initial_population * np.exp(self.growth_rate * t)) / (self.carrying_capacity + self.initial_population * (np.exp(self.growth_rate * t) - 1))  
        return t, population  

    def monte_carlo_simulation(self, num_simulations=100):  
        results = []  
        for _ in range(num_simulations):  
            random_growth_rate = np.random.normal(self.growth_rate, 0.05)  
            random_carrying_capacity = np.random.normal(self.carrying_capacity, 5)  
            self.growth_rate = random_growth_rate  
            self.carrying_capacity = random_carrying_capacity  
            t, population = self.logistic_growth()  
            results.append(population[-1])  
        return results  

    def plot_monte_carlo_results(self, results):  
        plt.figure(figsize=(10, 6))  
        plt.hist(results, bins=30, color='green', alpha=0.7)  
        plt.title('Monte Carlo Simulation of Final Population')  
        plt.xlabel('Final Population')  
        plt.ylabel('Frequency')  
        plt.show()  

if __name__ == "__main__":  
    initial_population = 20000000
    growth_rate = 0.5  
    carrying_capacity = 75000000
    time = 20  

    model = PopulationGrowth(initial_population, growth_rate, carrying_capacity, time)  
    monte_carlo_results = model.monte_carlo_simulation()  
    model.plot_monte_carlo_results(monte_carlo_results)
import numpy as np  
import matplotlib.pyplot as plt  
import seaborn as sns  

class PopulationGrowth:  
    def __init__(self, initial_population, growth_rate, carrying_capacity, time):  
        self.initial_population = initial_population  
        self.growth_rate = growth_rate  
        self.carrying_capacity = carrying_capacity  
        self.time = time  

    def logistic_growth(self):  
        t = np.linspace(0, self.time, num=100)  
        population = (self.carrying_capacity * self.initial_population * np.exp(self.growth_rate * t)) / (self.carrying_capacity + self.initial_population * (np.exp(self.growth_rate * t) - 1))  
        return t, population  

    def sensitivity_analysis(self, param_variation=0.1):  
        original_growth_rate = self.growth_rate  
        variations = [original_growth_rate - param_variation, original_growth_rate, original_growth_rate + param_variation]  
        results = {}  
        for rate in variations:  
            self.growth_rate = rate  
            t, population = self.logistic_growth()  
            results[rate] = population[-1]  # Final population  
        self.growth_rate = original_growth_rate  
        return results  

    def plot_sensitivity_analysis(self, results):  
        plt.figure(figsize=(10, 6))  
        sns.barplot(x=list(results.keys()), y=list(results.values()))  
        plt.title('Sensitivity Analysis of Growth Rate')  
        plt.xlabel('Growth Rate')  
        plt.ylabel('Final Population')  
        plt.show()  

if __name__ == "__main__":  
    initial_population = 20000000
    growth_rate = 0.5  
    carrying_capacity = 75000000 
    time = 20  

    model = PopulationGrowth(initial_population, growth_rate, carrying_capacity, time)  
    sensitivity_results = model.sensitivity_analysis()  
    model.plot_sensitivity_analysis(sensitivity_results)
import pandas as pd  
import yfinance as yf  
from sklearn.model_selection import train_test_split  
from sklearn.linear_model import LinearRegression  
import matplotlib.pyplot as plt  

# Fetch historical stock data  
def fetch_data(ticker):  
    stock_data = yf.download(ticker, start='2015-01-01', end='2023-01-01')  
    return stock_data  

# Prepare the dataset for training  
def prepare_data(data):  
    data['Return'] = data['Close'].pct_change()  
    data['Lag1'] = data['Return'].shift(1)  
    data = data.dropna()  
    X = data[['Lag1']]  
    y = data['Return']  
    return train_test_split(X, y, test_size=0.2, random_state=42)  

# Train the model  
def train_model(X_train, y_train):  
    model = LinearRegression()  
    model.fit(X_train, y_train)  
    return model  

# Plot predictions  
def plot_predictions(model, X_test, y_test):  
    y_pred = model.predict(X_test)  
    plt.figure(figsize=(10, 6))  
    plt.scatter(X_test, y_test, color='blue', label='Actual Returns')  
    plt.scatter(X_test, y_pred, color='red', label='Predicted Returns')  
    plt.title('Stock Return Predictions')  
    plt.xlabel('Lagged Return')  
    plt.ylabel('Return')  
    plt.legend()  
    plt.show()  

if __name__ == "__main__":  
    ticker = 'AAPL'  # Example: Apple Inc.  
    stock_data = fetch_data(ticker)  
    X_train, X_test, y_train, y_test = prepare_data(stock_data)  
    model = train_model(X_train, y_train)  
    plot_predictions(model, X_test, y_test)
# #Project 1
def add_income(income_dict):
    source = input("Enter income source: ")
    amount = float(input("Enter income amount: "))
    income_dict[source] = amount

def add_expense(expense_dict):
    category = input("Enter expense category: ")
    amount = float(input("Enter expense amount: "))
    expense_dict[category] = expense_dict.get(category, 0) + amount

def view_summary(income_dict, expense_dict):
    total_income = sum(income_dict.values())
    total_expenses = sum(expense_dict.values())
    balance = total_income - total_expenses
    print(f"Total Income: ${total_income:.2f}")
    print(f"Total Expenses: ${total_expenses:.2f}")
    print(f"Remaining Balance: ${balance:.2f}")

def main():
    income_dict = {}
    expense_dict = {}
    while True:
        print("\n1. Add Income")
        print("2. Add Expense")
        print("3. View Summary")
        print("4. Exit")
        choice = input("Choose an option: ")
        if choice == '1':
            add_income(income_dict)
        elif choice == '2':
            add_expense(expense_dict)
        elif choice == '3':
            view_summary(income_dict, expense_dict)
        elif choice == '4':
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "main":
    main()
import numpy as np  
import matplotlib.pyplot as plt  
import seaborn as sns  
import pandas as pd  

class PopulationGrowth:  
    def __init__(self, initial_population, growth_rate, carrying_capacity, time):  
        self.initial_population = initial_population  
        self.growth_rate = growth_rate  
        self.carrying_capacity = carrying_capacity  
        self.time = time  
        self.population_data = None  

    def logistic_growth(self):  
        t = np.linspace(0, self.time, num=100)  
        population = (self.carrying_capacity * self.initial_population * np.exp(self.growth_rate * t)) / (self.carrying_capacity + self.initial_population * (np.exp(self.growth_rate * t) - 1))  
        self.population_data = pd.DataFrame({'Time': t, 'Population': population})  
        return t, population  

    def sensitivity_analysis(self, param_variation=0.1):  
        original_growth_rate = self.growth_rate  
        variations = [original_growth_rate - param_variation, original_growth_rate, original_growth_rate + param_variation]  
        results = {}  
        for rate in variations:  
            self.growth_rate = rate  
            t, population = self.logistic_growth()  
            results[rate] = population[-1]  # Final population  
        self.growth_rate = original_growth_rate  
        return results  

    def monte_carlo_simulation(self, num_simulations=100):  
        results = []  
        for _ in range(num_simulations):  
            random_growth_rate = np.random.normal(self.growth_rate, 0.05)  
            random_carrying_capacity = np.random.normal(self.carrying_capacity, 5)  
            self.growth_rate = random_growth_rate  
            self.carrying_capacity = random_carrying_capacity  
            t, population = self.logistic_growth()  
            results.append(population[-1])  
        return results  

    def plot_growth(self):  
        t, population = self.logistic_growth()  
        plt.figure(figsize=(10, 6))  
        plt.plot(t, population, label='Population Growth', color='blue')  
        plt.title('Logistic Population Growth Model')  
        plt.xlabel('Time')  
        plt.ylabel('Population Size')  
        plt.axhline(y=self.carrying_capacity, color='red', linestyle='--', label='Carrying Capacity')  
        plt.legend()  
        plt.grid()  
        plt.show()  

    def plot_sensitivity_analysis(self, results):  
        plt.figure(figsize=(10, 6))  
        sns.barplot(x=list(results.keys()), y=list(results.values()))  
        plt.title('Sensitivity Analysis of Growth Rate')  
        plt.xlabel('Growth Rate')  
        plt.ylabel('Final Population')  
        plt.show()  

    def plot_monte_carlo_results(self, results):  
        plt.figure(figsize=(10, 6))  
        plt.hist(results, bins=30, color='green', alpha=0.7)  
        plt.title('Monte Carlo Simulation of Final Population')  
        plt.xlabel('Final Population')  
        plt.ylabel('Frequency')  
        plt.show()  

if __name__ == "__main__":  
    initial_population = 20000000
    growth_rate = 0.5  
    carrying_capacity = 75000000
    time = 20  

    model = PopulationGrowth(initial_population, growth_rate, carrying_capacity, time)  
    model.plot_growth()  

    # Sensitivity Analysis  
    sensitivity_results = model.sensitivity_analysis()  
    model.plot_sensitivity_analysis(sensitivity_results)  

    # Monte Carlo Simulation  
    monte_carlo_results = model.monte_carlo_simulation()  
    model.plot_monte_carlo_results(monte_carlo_results) 
#   #Bonus1 Sensitivity Analysis Function
import pandas as pd  
import numpy as np  
import matplotlib.pyplot as plt

# Load the population dataset  
df = pd.read_csv(r"E:\Project\1population_data.csv")  # Replace with your file path

# Function to conduct sensitivity analysis  
def sensitivity_analysis(df):
    # Print column names for debugging  
    print("Columns in DataFrame:", df.columns)

    # Strip whitespace from column names  
    df.columns = df.columns.str.strip()

    # Check if 'Country Name' column exists  
    if 'Country Name' not in df.columns:
        print("Error: 'Country Name' column not found in the DataFrame.")
        return

    results = {}
    for country in df['Country Name'].unique():
        country_data = df[df['Country Name'] == country]

        # Define birth, death, and immigration rates  
        birth_rates = np.arange(0.23, 0.26, 0.01)  # Adjusted range
        death_rates = np.arange(0.08, 0.25, 0.08)  # Adjusted range
        immigration_rates = np.arange(0.16, 0.21, 0.02)  # Adjusted range

        growth_rates = []
        for birth_rate in birth_rates:
            for death_rate in death_rates:
                for immigration_rate in immigration_rates:
                    growth = birth_rate - death_rate + immigration_rate
                    growth_rates.append((birth_rate, death_rate, immigration_rate, growth))

        results[country] = growth_rates

    # Plotting results  
    plt.figure(figsize=(10, 6))
    for country, growth_data in results.items():
        growth_values = [g[3] for g in growth_data]
        birth_values = [g[0] for g in growth_data]
        plt.plot(birth_values, growth_values, label=country)

    plt.title('Sensitivity Analysis of Population Growth')
    plt.xlabel('Adjusted Birth Rate')
    plt.ylabel('Population Growth Rate')
    plt.axhline(0, color='red', linestyle='--')  # Zero growth line  
    plt.legend()
    plt.grid()
    plt.show()

sensitivity_analysis(df)

#---------------------------------------------------------------------------------------------------------------------

# # BONUS 2 Economic Influences on Population Growth in Asian Tigers

import pandas as pd  
import matplotlib.pyplot as plt

# Load the population dataset  
population_df = pd.read_csv(r"E:\Project\1population_data.csv")  # Replace with your file path

# Transform the population DataFrame to long format  
population_df = population_df.melt(id_vars=['Country Name'], 
                                    var_name='Year', 
                                    value_name='Population')

# Convert Year to string to match other datasets  
population_df['Year'] = population_df['Year'].astype(str)

# Load the economic dataset  
economic_df = pd.read_csv(r"E:\Project\economic_data.csv")  # Replace with your file path  
economic_df['Year'] = economic_df['Year'].astype(str)  # Ensure Year is a string

# Load the pollution dataset  
pollution_df = pd.read_csv(r"E:\Project\pollution_data_1960_2023.csv")  # Updated path to the new pollution dataset  
pollution_df['Year'] = pollution_df['Year'].astype(str)  # Ensure Year is a string

# Strip whitespace from column names  
population_df.columns = population_df.columns.str.strip()
economic_df.columns = economic_df.columns.str.strip()
pollution_df.columns = pollution_df.columns.str.strip()

# Merge datasets on 'Country Name' and 'Year'
merged_df = pd.merge(population_df, economic_df, on=['Country Name', 'Year'], how='inner')
merged_df = pd.merge(merged_df, pollution_df, on=['Country Name', 'Year'], how='inner')  # Merge with pollution data

# Check if the merge was successful  
print("Merged DataFrame:")
print(merged_df.head())
print("Merged DataFrame Columns:", merged_df.columns)

# Calculate GDP Growth Percentage  
merged_df['GDP Growth (%)'] = merged_df.groupby('Country Name')['GDP'].pct_change() * 100

# Calculate Population Growth Percentage  
merged_df['Population Growth (%)'] = merged_df.groupby('Country Name')['Population'].pct_change() * 100

# Plotting GDP growth vs Population growth with dual y-axes
plt.figure(figsize=(10, 6))

# Create the first y-axis for GDP Growth (%)
ax1 = plt.gca()
for country in merged_df['Country Name'].unique():
    country_data = merged_df[merged_df['Country Name'] == country]
    ax1.plot(country_data['Year'], country_data['GDP Growth (%)'], label=f"{country} - GDP", marker='o')

ax1.set_xlabel('Year')
ax1.set_ylabel('GDP Growth (%)', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')
ax1.grid()

# Create the second y-axis for Population Growth (%)
ax2 = ax1.twinx()
for country in merged_df['Country Name'].unique():
    country_data = merged_df[merged_df['Country Name'] == country]
    ax2.plot(country_data['Year'], country_data['Population Growth (%)'], label=f"{country} - Population", linestyle='--', marker='x')

ax2.set_ylabel('Population Growth (%)', color='green')
ax2.tick_params(axis='y', labelcolor='green')

# Add a title and legend
plt.title('Economic Influences on Population Growth in Asian Tigers')
fig = plt.gcf()
fig.tight_layout()  # Adjust layout to prevent overlap

plt.legend(loc='upper left', bbox_to_anchor=(1.05, 1), borderaxespad=0.)
plt.show()

# ---------------------------------------------------------------------------------------------

# #Bonus 3  Environmental Factors

import pandas as pd  
import matplotlib.pyplot as plt

# Load the population dataset  
population_df = pd.read_csv(r"E:\Project\1population_data.csv")  # Replace with your file path

# Transform the population DataFrame to long format  
population_df = population_df.melt(id_vars=['Country Name'], 
                                    var_name='Year', 
                                    value_name='Population')

# Convert Year to string to match other datasets  
population_df['Year'] = population_df['Year'].astype(str)

# Load the economic dataset  
economic_df = pd.read_csv(r"E:\Project\economic_data.csv")  # Replace with your file path  
economic_df['Year'] = economic_df['Year'].astype(str)  # Ensure Year is a string

# Load the pollution dataset  
pollution_df = pd.read_csv(r"E:\Project\pollution_data_1960_2023.csv")  # Updated path to the new pollution dataset  
pollution_df['Year'] = pollution_df['Year'].astype(str)  # Ensure Year is a string

# Strip whitespace from column names  
population_df.columns = population_df.columns.str.strip()
economic_df.columns = economic_df.columns.str.strip()
pollution_df.columns = pollution_df.columns.str.strip()

# Merge datasets on 'Country Name' and 'Year'
merged_df = pd.merge(population_df, economic_df, on=['Country Name', 'Year'], how='inner')
merged_df = pd.merge(merged_df, pollution_df, on=['Country Name', 'Year'], how='inner')  # Merge with pollution data

# Check if the merge was successful  
print("Merged DataFrame:")
print(merged_df.head())
print("\nMerged DataFrame Summary:")
print(merged_df.describe())

# Now plot pollution levels from 1960 to 2023 for each country  
plt.figure(figsize=(12, 8))
for country in merged_df['Country Name'].unique():
    country_data = merged_df[merged_df['Country Name'] == country]
    
    # Convert Year to numeric for proper plotting  
    country_data['Year'] = country_data['Year'].astype(int)
    
    # Plotting pollution levels against years  
    plt.plot(country_data['Year'], country_data['Pollution Level (PM2.5)'], marker='o', label=country)

plt.title('Pollution Levels (PM2.5) from 1960 to 2023')
plt.xlabel('Year')
plt.ylabel('Pollution Level (PM2.5) in µg/m³')
plt.xticks(range(1960, 2024, 2))  # Set x-ticks for every 2 years  
plt.grid()
plt.legend()
plt.show()

# # ---------------------------------------------------------------------------------------------------------------

# # Bonus 4 Stochastic Modeling Using Monte Carlo Simulations

import pandas as pd  
import numpy as np  
import matplotlib.pyplot as plt

# Load the population dataset  
population_df = pd.read_csv(r"E:\Project\1population_data.csv")  # Replace with your file path

# Transform the population DataFrame to long format  
population_df = population_df.melt(id_vars=['Country Name'], 
                                    var_name='Year', 
                                    value_name='Population')

# Convert Year to string to match other datasets  
population_df['Year'] = population_df['Year'].astype(str)

# Load the economic dataset  
economic_df = pd.read_csv(r"E:\Project\economic_data.csv")  # Replace with your file path  
economic_df['Year'] = economic_df['Year'].astype(str)  # Ensure Year is a string

# Load the immigration dataset  
immigration_df = pd.read_csv(r"E:\Project\immigration_data.csv")  # Ensure this file is created and available  
immigration_df['Year'] = immigration_df['Year'].astype(str)  # Ensure Year is a string

# Strip whitespace from column names  
population_df.columns = population_df.columns.str.strip()
economic_df.columns = economic_df.columns.str.strip()
immigration_df.columns = immigration_df.columns.str.strip()

# Merge datasets on 'Country Name' and 'Year'
merged_df = pd.merge(population_df, economic_df, on=['Country Name', 'Year'], how='inner')
merged_df = pd.merge(merged_df, immigration_df, on=['Country Name', 'Year'], how='inner')  # Merge with immigration data

# Calculate Population Growth Percentage  
merged_df['Population Growth (%)'] = merged_df['Population'].pct_change() * 100

# Drop the redundant column and rename
merged_df = merged_df.drop(columns=['Immigration Rate_y'])
merged_df.rename(columns={'Immigration Rate_x': 'Immigration Rate'}, inplace=True)

# Define simulation parameters  
num_simulations = 1000  # Number of Monte Carlo simulations  
years_to_simulate = 10  # Years into the future to simulate  

# Run Monte Carlo simulations for each country
for country in merged_df['Country Name'].unique():
    country_data = merged_df[merged_df['Country Name'] == country]
    
    # Analyze the first four elements
    for i in range(min(4, len(country_data))):
        # Start with the last known population
        last_population = country_data['Population'].iloc[i]
        
        # Run simulations
        simulations = []
        for _ in range(num_simulations):
            simulated_population = last_population
            
            for year in range(years_to_simulate):
                # Randomly adjust population growth rate based on historical data  
                growth_rate = np.random.normal(loc=country_data['Population Growth (%)'].mean(), 
                                               scale=country_data['Population Growth (%)'].std())
                immigration_rate = np.random.normal(loc=country_data['Immigration Rate'].mean(), 
                                                    scale=country_data['Immigration Rate'].std())
                
                # Calculate new population (simple model: population growth + immigration)
                simulated_population += simulated_population * (growth_rate / 100) + immigration_rate
                
            simulations.append(simulated_population)
        
        # Plotting the results for each element
        plt.figure(figsize=(12, 8))
        plt.hist(simulations, bins=30, alpha=0.5, label=f'{country} - Data Point {i+1}')
        plt.title(f'Monte Carlo Simulations of Future Population Growth for {country} - Data Point {i+1}')
        plt.xlabel('Simulated Population After 10 Years')
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid()
        plt.show()
        break  # Ensure only one plot per country

#---------------------------------------------------------------------------------------------------------------------

#   #Bonus5 Impact of Immigration:

import pandas as pd  
import matplotlib.pyplot as plt

# Load the population dataset  
population_df = pd.read_csv(r"E:\Project\1population_data.csv")  # Replace with your file path

# Load the economic dataset  
economic_df = pd.read_csv(r"E:\Project\economic_data.csv")  # Replace with your file path

# Strip whitespace from column names  
population_df.columns = population_df.columns.str.strip()
economic_df.columns = economic_df.columns.str.strip()

# Merge datasets on 'Country Name'
merged_df = pd.merge(population_df, economic_df, on='Country Name', how='inner')

# Check if the merge was successful  
print("Merged DataFrame:")
print(merged_df.head())

# Plotting Immigration Rate vs Population Growth  
plt.figure(figsize=(10, 6))
for country in merged_df['Country Name'].unique():
    country_data = merged_df[merged_df['Country Name'] == country]
    
    # Calculate Population Growth for each year  
    # Create a new column for Population Growth (%) for every year  
    for year in range(1961, 2023):  # Assuming we have data from 1960 to 2023  
        previous_year = str(year - 1)
        current_year = str(year)
        
        if previous_year in country_data.columns and current_year in country_data.columns:
            growth = ((country_data[current_year].values[0] - country_data[previous_year].values[0]) / 
                       country_data[previous_year].values[0]) * 100
            
            # Append the growth value to the country_data DataFrame  
            country_data.loc[country_data['Year'] == year, 'Population Growth (%)'] = growth

    # Now plot the immigration rate against population growth  
    plt.scatter(country_data['Immigration Rate'], country_data['Population Growth (%)'], label=country)

plt.title('Impact of Immigration on Population Growth in Asian Tigers')
plt.xlabel('Immigration Rate')
plt.ylabel('Population Growth (%)')
plt.grid()
plt.legend()
plt.show()

# # -----------------------------------------------------------------------------------

# Program 1: Comparative Analysis  
import pandas as pd  
import matplotlib.pyplot as plt

# Load Population Data  
data = pd.read_csv(r"E:\Project\1population_data.csv")
data.columns = data.columns.str.strip()
data.set_index('Country Name', inplace=True)

# Transpose the DataFrame for easier access to country data  
data_transposed = data.T

def comparative_analysis(data):
    plt.figure(figsize=(12, 6))
    plt.plot(data.index, data['Hong Kong'], label='Hong Kong', color='blue')
    plt.plot(data.index, data['Singapore'], label='Singapore', color='green')
    plt.plot(data.index, data['South Korea'], label='South Korea', color='orange')
    plt.plot(data.index, data['Taiwan'], label='Taiwan', color='red')
    plt.title('Population Growth in Asian Tigers vs Global Trends')
    plt.xlabel('Year')
    plt.ylabel('Population')
    plt.legend()
    plt.xticks(rotation=90)
    plt.grid()
    plt.show()

comparative_analysis(data_transposed)

# ----------------------------------------------------------------------------------------

# Program 2: Model Performance Metrics for Four Countries with Visualization  
import pandas as pd  
import numpy as np  
import matplotlib.pyplot as plt  
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Population Data  
data = pd.read_csv(r"E:\Project\1population_data.csv")
data.columns = data.columns.str.strip()
data.set_index('Country Name', inplace=True)

def model_performance_metrics(y_true, y_pred):
    if len(y_true) < 2 or len(y_pred) < 2:
        return None, None, None  # Return None if not enough data points
    
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, r2

def plot_model_performance(countries, actual_populations, predicted_populations):
    # Initialize lists to hold performance metric values  
    mae_values = []
    mse_values = []
    r2_values = []
    
    # Calculate metrics for each country  
    for country in countries:
        y_true = actual_populations.loc[country].dropna()  # Drop NaNs  
        y_pred = predicted_populations.loc[country].dropna()  # Drop NaNs
        
        # Calculate performance metrics  
        mae, mse, r2 = model_performance_metrics(y_true, y_pred)
        
        if mae is not None and mse is not None and r2 is not None:  # Check if metrics were calculated  
            mae_values.append(mae)
            mse_values.append(mse)
            r2_values.append(r2)
        else:
            print(f"Not enough data for {country}. Skipping metrics calculation.")
            mae_values.append(0)  # Fallback value  
            mse_values.append(0)  # Fallback value  
            r2_values.append(0)   # Fallback value

    # Creating bar plots for the metrics  
    metrics = ['MAE', 'MSE', 'R²']
    values = [mae_values, mse_values, r2_values]
    
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, metric in enumerate(metrics):
        if values[i]:  # Check if values are available  
            ax[i].bar(countries, values[i], color=['blue', 'green', 'orange', 'red'][:len(values[i])])
            ax[i].set_title(f'{metric} for Each Country')
            ax[i].set_ylabel(metric)
            ax[i].grid()
            ax[i].set_ylim(0, max(max(values[i]), 1) * 1.2)  # Default to 1 if all values are 0  
        else:
            ax[i].set_title(f'{metric} for Each Country')
            ax[i].set_ylabel(metric)
            ax[i].grid()
            ax[i].set_ylim(0, 1)  # Default y-axis limits if no values

    plt.tight_layout()
    plt.show()

# Example usage with data for four countries  
countries = ['Hong Kong', 'Singapore', 'South Korea', 'Taiwan']
# Load population data for multiple years  
actual_populations = data.loc[countries]  # Get population data for multiple years

# Check if actual populations contain NaN values  
print("Actual Populations:")
print(actual_populations)

# Generate predicted populations with noise for demonstration  
np.random.seed(0)  
predicted_populations = actual_populations + np.random.normal(0, 200000, actual_populations.shape)  # Increased noise

# Create a DataFrame for predicted populations  
predicted_df = pd.DataFrame(predicted_populations, index=countries, columns=actual_populations.columns)

# Check if predicted populations contain NaN values  
print("Predicted Populations:")
print(predicted_df)

# Calculate R² for each year and plot  
r2_by_year = {}
for year in actual_populations.columns:
    r2_by_year[year] = []
    for country in countries:
        y_true = actual_populations.loc[country, year]
        y_pred = predicted_df.loc[country, year]
        
        # Only calculate if we have valid data  
        if not np.isnan(y_true) and not np.isnan(y_pred):
            # Calculate R² using the actual populations for the year and the predicted  
            r2 = model_performance_metrics(actual_populations.loc[country], predicted_df.loc[country])[2]
            r2_by_year[year].append(r2)
        else:
            r2_by_year[year].append(np.nan)

# Create a DataFrame for R² values  
r2_df = pd.DataFrame(r2_by_year, index=countries)

# Print the R² DataFrame to check its structure  
print("R² DataFrame:")
print(r2_df)

# Plot R² values over the years  
r2_df.T.plot(figsize=(15, 5), title='R² Values Over Years', marker='o')
plt.ylabel('R² Value')
plt.xlabel('Year')
plt.grid()
plt.show()

# Combine actual and predicted populations into a single DataFrame  
combined_df = pd.concat([actual_populations, predicted_df], axis=1)
combined_df.columns = pd.MultiIndex.from_product([['Actual', 'Predicted'], actual_populations.columns])

# Display the combined DataFrame  
print("Combined Population Data:")
print(combined_df)

# Optionally, save the combined DataFrame to a CSV file  
combined_df.to_csv('predicted_population_table.csv')

# Call the function to plot the performance metrics  
plot_model_performance(countries, actual_populations, predicted_df)

# ----------------------------------------------------------------------------------------

# Program 3: Time Series Analysis  
import pandas as pd  
import matplotlib.pyplot as plt  
from statsmodels.tsa.seasonal import seasonal_decompose

# Load Population Data  
data = pd.read_csv(r"E:\Project\1population_data.csv")
data.columns = data.columns.str.strip()
data.set_index('Country Name', inplace=True)

# Transpose the DataFrame for easier access to country data  
data_transposed = data.T

def time_series_analysis(data):
    countries = ['Hong Kong', 'Singapore', 'South Korea', 'Taiwan']
    for country in countries:
        if country in data.columns:
            decomposition = seasonal_decompose(data[country], model='additive', period=5)
            decomposition.plot()
            plt.title(f'Time Series Decomposition for {country}')
            #plt.grid()
            plt.xticks(rotation=90)
            plt.show()
        else:
            print(f"{country} is not available in the data.")

time_series_analysis(data_transposed)

# ----------------------------------------------------------------------------------------

# Program 4: Policy Implications for Four Countries  
import pandas as pd  
import matplotlib.pyplot as plt

# Load Population Data  
data = pd.read_csv(r"E:\Project\1population_data.csv")
data.columns = data.columns.str.strip()
data.set_index('Country Name', inplace=True)

def policy_implications(data):
    plt.figure(figsize=(10, 5))
    
    countries = ['Hong Kong', 'Singapore', 'South Korea', 'Taiwan']
    projected_populations = []  # List to hold projected populations
    
    for country in countries:
        if country in data.index:
            # Calculate projected population (current + 100,000)
            projected_population = data.loc[country].iloc[-1] + 100000  
            projected_populations.append(projected_population)
        else:
            print(f"'{country}' is not found in the data.")
            projected_populations.append(0)  # Append 0 if country not found
            
    # Create the bar plot  
    plt.bar(countries, projected_populations, color=['blue', 'green', 'orange', 'red'])
    plt.title('Projected Infrastructure Needs for Selected Countries')
    plt.xlabel('Country')
    plt.ylabel('Projected Population')
    plt.grid()  # Add grid lines  
    plt.show()

policy_implications(data)

# ----------------------------------------------------------------------------------------

# Program 5: Demographic Breakdown  
import pandas as pd  
import seaborn as sns  
import matplotlib.pyplot as plt

def demographic_breakdown():
    try:
        demo_data = pd.read_csv(r"E:\Project\demographic_data.csv")  # Load the demographic data file  
        sns.barplot(x='Age Group', y='Population', hue='Country', data=demo_data)
        plt.title('Population by Age Group')
        plt.grid()
        plt.show()
    except FileNotFoundError:
        print("Demographic data file not found. Please check the file path.")

demographic_breakdown()

# ----------------------------------------------------------------------------------------

# Program 6: Scenario Analysis for Four Countries  
import pandas as pd  
import matplotlib.pyplot as plt

# Load Population Data  
data = pd.read_csv(r"E:\Project\1population_data.csv")
data.columns = data.columns.str.strip()
data.set_index('Country Name', inplace=True)

def scenario_analysis(data):
    plt.figure(figsize=(12, 6))
    
    # Define the countries to analyze  
    countries = ['Hong Kong', 'Singapore', 'South Korea', 'Taiwan']
    scenarios = ['Current Policy', 'Increased Immigration', 'Decreased Birth Rate']
    
    for country in countries:
        if country in data.index:
            # Get the last available population data for the country  
            current_population = data.loc[country].iloc[-1]
            values = [current_population, 
                      current_population + 50000, 
                      current_population - 30000]
            
            # Plot the values for the current country  
            plt.bar([f"{country} - {scenario}" for scenario in scenarios], values, alpha=0.6, label=country)
        else:
            print(f"{country} is not found in the data.")
    
    plt.title('Scenario Analysis of Population Growth for Selected Countries')
    plt.ylabel('Projected Population')
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()  # Adjust layout to prevent overlap  
    plt.grid()
    plt.show()

# Call the function to perform the scenario analysis  
scenario_analysis(data)

# ----------------------------------------------------------------------------------------
# Program 7: Correlation Analysis  
import pandas as pd  
import seaborn as sns  
import matplotlib.pyplot as plt

# Load Population Data  
data = pd.read_csv(r"E:\Project\1population_data.csv")
data.columns = data.columns.str.strip()
data.set_index('Country Name', inplace=True)

def correlation_analysis(data):
    correlation_matrix = data.corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Analysis of Population Growth')
    plt.xticks(rotation=90)
    plt.grid()
    plt.show()

correlation_analysis(data)

# ----------------------------------------------------------------------------------------
# Program 9: Statistical Testing for Four Countries  
import pandas as pd  
import matplotlib.pyplot as plt  
from scipy import stats  
from itertools import combinations

# Load Population Data  
data = pd.read_csv(r"E:\Project\1population_data.csv")
data.columns = data.columns.str.strip()
data.set_index('Country Name', inplace=True)

def statistical_testing(data):
    countries = ['Hong Kong', 'Singapore', 'South Korea', 'Taiwan']
    
    # Visualize the populations of the selected countries  
    plt.figure(figsize=(12, 6))
    
    for country in countries:
        if country in data.index:
            plt.plot(data.columns, data.loc[country], label=country)
        else:
            print(f"{country} is not available in the data.")
    
    plt.title('Population of Selected Countries Over Years')
    plt.xlabel('Year')
    plt.ylabel('Population')
    plt.legend()
    plt.xticks(rotation=90)
    plt.grid()
    plt.show()
    
    # Perform pairwise t-tests  
    for country1, country2 in combinations(countries, 2):
        if country1 in data.index and country2 in data.index:
            t_stat, p_value = stats.ttest_ind(data.loc[country1], data.loc[country2])
            print(f'T-test between {country1} and {country2}: t-statistic = {t_stat}, p-value = {p_value}')
        else:
            print(f"One or both countries ({country1}, {country2}) are not present in the data.")

statistical_testing(data)