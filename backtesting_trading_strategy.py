# Ziru LI
# zl3463
# ERMCPS5540 Tools for risk management


from collections import defaultdict
import wst.core.gromit as gromit
from wst.lib.tenor import tenor_add
import wst.core.analytics.bs as bs
from datetime import date, time
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from wst.configs.apps.wst_ide.profiles.startup import use_db
import time

gromit.ns.default_loc
use_db('dev.tmp.MYTEMPSPACE')
gromit.ns.db.get_namespaces()


class Asset(gromit.Object):
    """Represents a financial asset with a spot price, implied volatility, date, time, index, and historical prices."""

    def __init__(self, price, volatility, date, time, index, **kwargs):
        """
        Initializes the Asset with a given price, volatility, date, time, index, and historical prices.

        :param price: The spot price of the asset.
        :param volatility: The implied volatility for options on this asset.
        :param date: The date associated with the asset.
        :param time: The time associated with the asset (e.g., when the price was recorded).
        :param index: The index related to the asset (e.g., stock index or other classification).
        :param kwargs: Additional keyword arguments, if any.
        """
        self.price = price
        self.volatility = volatility
        self.date = date
        self.time = time
        self.index = index
        self.historical_prices = defaultdict(dict)  # 使用嵌套字典存储历史价格
        super().__init__(**kwargs)

    @gromit.fn(gromit.Stored)
    def Spot(self):
        """The spot price of the asset (assuming a flat forward curve)."""
        return self.price

    @gromit.fn(gromit.Stored)
    def Volatility(self):
        """The implied volatility for options on this asset (assumed constant)."""
        return self.volatility

    @gromit.fn(gromit.Stored)
    def Date(self):
        """The date associated with the asset."""
        return self.date

    @gromit.fn(gromit.Stored)
    def Time(self):
        """The time associated with the asset."""
        return self.time

    @gromit.fn(gromit.Stored)
    def Index(self):
        """The index related to the asset."""
        return self.index

    #@gromit.fn(gromit.Stored)
    def get_historical_prices(self):
        """Returns the historical prices as a nested dictionary."""
        print('Getting historical price .........')
        return {date: dict(times) for date, times in self.historical_prices.items()}

    @gromit.fn(gromit.Stored)
    def get_price_on_datetime(self, date=None, time=None):
        print('Getting.....')
        """Returns the price of the asset for a specific date and time."""
        return self.historical_prices.get(date, {}).get(time, None)

    @gromit.fn(gromit.Stored)
    def load_historical_prices_from_csv(self, file_path = None):
        df = pd.read_csv(file_path)
        for index, row in df.iterrows():
            date = row['Date']
            time = row['Time']
            price = row['Adj Close']
            if date and time:  # Ensure date and time are provided
                self.historical_prices[date][time] = price  # 存储日期和时间对应的价格


class TradingStrategy(gromit.Object):

    def __init__(self, sample_asset,**kwargs):
        """
        Initializes the TradingStrategy with an Asset instance.
        :param asset: An instance of the Asset class that contains historical price data.
        """
        self.asset = sample_asset
        super().__init__(**kwargs)

    @gromit.fn(gromit.Stored)
    def extract_closing_prices(self):
        """Extract the closing prices for each day from the Asset's historical prices."""
        print("Extracting closing price...........")
        closing_prices = {}
        historical_prices = self.asset.get_historical_prices()
        for date, times in historical_prices.items():
            # Get the last entry for the day as the closing price
            last_time = max(times.keys())  # Get the latest time
            price_str = times[last_time]  # Get the price as a string

            # Check if the price string can be converted to float
            try:
                closing_prices[date] = float(price_str)  # Store as float
            except ValueError:
                print(f"Warning: Non-numeric closing price '{price_str}' for date {date}.")

        return closing_prices

    @gromit.fn(gromit.Stored)
    def strategy_1(self):

        print("calculating strategy 1.........")
        """Run Strategy 1 and output daily return and volatility."""
        closing_prices = self.extract_closing_prices()
        daily_returns = {}
        previous_close = None

        for date in sorted(closing_prices.keys()):
            current_close = closing_prices[date]
            if previous_close is not None:
                # Calculate return as a percentage change
                daily_return = (current_close - previous_close) / previous_close * 100
                daily_returns[date] = daily_return
            previous_close = current_close

        returns = daily_return

        returns_list = list(daily_returns.values())
        if len(returns_list) > 0:
            daily_volatility = np.std(returns_list)  # Standard deviation is the volatility
        else:
            daily_volatility = 0

        daily_returns = []
        daily_volatilities = []

        historical_prices = self.asset.get_historical_prices()

        for date in historical_prices.keys():
            try:
                opening_price = historical_prices[date][min(historical_prices[date].keys())]
                closing_price = closing_prices[date]
                daily_return = (closing_price - float(opening_price)) / float(opening_price)
                daily_volatility = np.std([float(price) for price in historical_prices[date].values()])
                daily_returns.append(daily_return)
                daily_volatilities.append(daily_volatility)
                print(f"Date: {date}, Daily Return: {daily_return:.2%}, Daily Volatility: {daily_volatility:.4f}")
            except Exception as e:
                print(f"Error processing date {date}: {e}")

        # Calculate average return and volatility
        if not daily_returns:
            raise ValueError("No daily returns available to calculate average")

        avg_return = np.mean(daily_returns)
        avg_volatility = np.mean(daily_volatilities)
        print(f"\nStrategy 1 - Average Daily Return: {avg_return:.2%}, Average Daily Volatility: {avg_volatility:.4f}")

    @gromit.fn(gromit.Stored)
    def strategy_2(self, window=20, num_std=2):
        """Run Strategy 2 (Bollinger Bands) and output signals."""
        print("calculating the strategy 2 .......")
        closing_prices = self.extract_closing_prices()
        closing_prices_list = list(closing_prices.values())

        try:
            if len(closing_prices_list) < window:
                # 20 is the window size
                raise ValueError("Not enough prices to calculate Bollinger Bands.")

            rolling_mean = np.convolve(closing_prices_list, np.ones(window) / window, mode='valid')
            rolling_std = np.array([np.std(closing_prices_list[i-window:i]) for i in range(window, len(closing_prices_list) + 1)])

            upper_band = rolling_mean + (rolling_std * num_std)
            lower_band = rolling_mean - (rolling_std * num_std)

        except ValueError as e:
            print(e)
            return None, None

        daily_returns = []
        daily_volatility_values = []

        # Print the results
        for i in range(len(rolling_mean)):
            date = sorted(closing_prices.keys())[i + window - 1]
            price = closing_prices_list[i + window - 1]
            if price > upper_band[i]:
                print(f"Date: {date}, Signal: Sell, Price: {price:.2f}")
            elif price < lower_band[i]:
                print(f"Date: {date}, Signal: Buy, Price: {price:.2f}")
            else:
               print(f"Date: {date}, Signal: Hold, Price: {price:.2f}")

            daily_return = (price - closing_prices_list[i + window - 1 - 1]) / closing_prices_list[i + window - 1 - 1]
            daily_returns.append(daily_return)
            daily_volatility_values.append(np.std(closing_prices_list[max(0, i + window - 1 - window):i + window - 1 + 1]))

        if not daily_returns:
            raise ValueError("No daily returns available to calculate average")

        avg_return = np.mean(daily_returns)
        avg_volatility = np.mean(daily_volatility_values)
        print(f"\nStrategy 2 - Average Daily Return: {avg_return:.2%}, Average Daily Volatility: {avg_volatility:.4f}")

        return avg_return, avg_volatility

    @gromit.fn(gromit.Stored)
    def strategy_3(self, stop_loss_threshold=0.01):
        print('calculating strategy 3......')
        """Run Strategy 3 (Stop Loss) and output daily return and volatility."""
        daily_returns = []
        daily_volatilities = []

        for date in self.asset.get_historical_prices().keys():
            try:
                prices = [float(price) for price in self.asset.get_historical_prices().get(date, {}).values()]
                if len(prices) > 1:
                    opening_price = prices[0]
                    closing_price = prices[-1]
                    stop_loss_price = opening_price * (1 - stop_loss_threshold)  # Calculate stop loss price
                    daily_return = (closing_price - opening_price) / opening_price
                    daily_volatility = np.std(prices)

                    # Check if stop loss is triggered
                    if closing_price < stop_loss_price:
                        print(f"Stop Loss Triggered on {date}: Closing price {closing_price:.2f} below stop loss {stop_loss_price:.2f}")

                    daily_returns.append(daily_return)
                    daily_volatilities.append(daily_volatility)

                    print(f"Date: {date}, Daily Return: {daily_return:.2%}, Daily Volatility: {daily_volatility:.4f}")
            except Exception as e:
                print(f"Error processing date {date}: {e}")

        if not daily_returns:
            raise ValueError("No daily returns available to calculate average")

        avg_return = np.mean(daily_returns)
        avg_volatility = np.mean(daily_volatilities)
        print(f"\nStrategy 3 - Average Daily Return: {avg_return:.2%}, Average Daily Volatility: {avg_volatility:.4f}")

    @gromit.fn(gromit.Stored)
    def run(self, strategy_number = None):
        """Select strategy to run."""
        if strategy_number == 1:
            self.strategy_1()
        elif strategy_number == 2:
            self.strategy_2()
        elif strategy_number == 3:
            self.strategy_3()
        else:
            print("Invalid strategy number. Please choose 1, 2, or 3.")

# Main execution
if __name__ == "__main__":

    # Load historical prices from CSV
    path1 = '/mnt/home0/wst/workspaces/zl3463.columbia.edu/default/columbia-master/columbia/zl3463/data/apple_hourly_stock_data_with_date_time.csv'
    path2 = '/mnt/home0/wst/workspaces/zl3463.columbia.edu/default/columbia-master/columbia/zl3463/data/MSFT_hourly_stock_data_with_date_time.csv'
    df = pd.read_csv(path1)
    first_row = df.iloc[0]

    df2 = pd.read_csv(path2)
    first_row2= df2.iloc[0]

    start_time = time.time()
    my_asset1 = gromit.ns.lookup_or_new('db://dev.tmp.MYTEMPSPACE/Asset1/',
        Asset,
        price=first_row['Adj Close'],
        volatility=0.0,
        date=first_row['Date'],
        time=first_row['Time'],
        index='AAPL'
    )
    my_asset1.load_historical_prices_from_csv(path1)
    historical_prices = my_asset1.get_historical_prices()
    print(my_asset1.get_price_on_datetime('2024-01-24','14:30:00'))
    print(my_asset1)
    strategy1 = gromit.ns.lookup_or_new('db://dev.tmp.MYTEMPSPACE/Strategy1/',
        TradingStrategy, sample_asset = my_asset1)



    my_asset2 = gromit.ns.lookup_or_new('db://dev.tmp.MYTEMPSPACE/Asset2/',
        Asset,
        price=first_row2['Adj Close'],
        volatility=0.0,
        date=first_row2['Date'],
        time=first_row2['Time'],
        index='MSFT'
    )
    my_asset2.load_historical_prices_from_csv(path2)
    historical_prices = my_asset2.get_historical_prices()
    print(my_asset2.get_price_on_datetime('2024-01-24','14:30:00'))
    print(my_asset2)
    strategy2 = gromit.ns.lookup_or_new('db://dev.tmp.MYTEMPSPACE/Strategy2/',
        TradingStrategy, sample_asset = my_asset2)


    # running time for different data
    start_time = time.time()
    print("***************************************************")
    print("the first time to running the asset1 in strategy 1 ")
    strategy1.run(1)
    end_time = time.time()
    a = (end_time - start_time)*1000000
    print("the first time to running the asset1 in strategy 1 : {:.6f} μs".format(a))
    print(" ")

    start_time5 = time.time()
    print("***************************************************")
    print("the first time to running the asset1 in strategy 2 ")
    strategy1.run(2)
    end_time5 = time.time()
    d = (end_time5 - start_time5)*1000000
    print("the first time to running the asset1 in strategy 2 {:.6f} μs".format(d))
    print(" ")

    start_time3 = time.time()
    print("***************************************************")
    print("the first time to running the asset2 in strategy 2 ")
    strategy2.run(2)
    end_time3= time.time()
    c = (end_time3 - start_time3)*1000000
    print("the first time to running the asset2 in strategy 2 {:.6f} μs".format(c))
    print(" ")

    start_time2 = time.time()
    print("***************************************************")
    print("the second time to running the asset1 in strategy 1 ")
    strategy1.run(1)
    end_time2 = time.time()
    b = (end_time2 - start_time2)*1000000
    print("the second time to running the asset1 in strategy 1 {:.6f} μs".format(b))
    print(" ")

    start_time6 = time.time()
    print("***************************************************")
    print("the second time to running the asset1 in strategy 2")
    strategy1.run(2)
    end_time6 = time.time()
    e = (end_time6 - start_time6)*1000000
    print("the second time to running the asset1 in strategy 2 {:.6f} μs".format(e))
    print(" ")

    start_time4 = time.time()
    print("***************************************************")
    print("the second time to running the asset2 in strategy 2 ")
    strategy2.run(2)
    end_time4= time.time()
    f = (end_time4 - start_time4)*1000000
    print("the second time to running the asset2 in strategy 2 {:.6f} μs".format(f))
    print(" ")

   
