import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

yields = pd.read_csv("yield_data.csv")
dgs1 = pd.read_csv("DGS1.csv")
dgs3 = pd.read_csv("DGS3.csv")
dgs30 = pd.read_csv("DGS30.csv")
dgs6m = pd.read_csv("DGS6MO.csv")
dgs7 = pd.read_csv("DGS7.csv")
dgs20 = pd.read_csv("DGS20.csv")
dgs1m = pd.read_csv("DGS1MO.csv")

yields = yields.rename(columns={'Unnamed: 0': 'Date'})
yields = yields.set_index("Date")
yields.index = pd.to_datetime(yields.index)

def format(df):
    df = df.rename(columns = {"observation_date" : "Date"})
    df = df.set_index("Date")
    df.index = pd.to_datetime(df.index)
    return df

dgs1 = format(dgs1)
dgs3 = format(dgs3)
dgs30 = format(dgs30)
dgs6m = format(dgs6m)
dgs7 = format(dgs7)
dgs20 = format(dgs20)
dgs1m = format(dgs1m)


yields = pd.concat([yields, dgs1, dgs3, dgs30, dgs6m, dgs7, dgs20, dgs1m], axis = 1)

yields = yields.rename(columns = {"DGS1" : "1yr", "DGS3" : "3yr", "DGS30" : "30yr", "DGS6MO" : "6mo", "DGS7" : "7yr", "DGS20" : "20yr", "DGS1MO" : "1mo"})
yields = yields[["1mo", "3mo", "6mo", "1yr", "2yr", "3yr", "5yr", "7yr", "10yr", "20yr","30yr"]]

tau_vals = np.array([(1/12), 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
y_vals = np.array([yields["1mo"].iloc[-1], yields["3mo"].iloc[-1], yields["6mo"].iloc[-1], yields["1yr"].iloc[-1], yields["2yr"].iloc[-1], yields["3yr"].iloc[-1], yields["5yr"].iloc[-1], yields["7yr"].iloc[-1], yields["10yr"].iloc[-1], yields["20yr"].iloc[-1], yields["30yr"].iloc[-1]])

def nelson_siegel(tau, beta0, beta1, beta2, lam):
    return beta0 + beta1 * ((1-np.exp(-tau / lam)) / (tau / lam)) + beta2 * (((1-np.exp(-tau / lam)) / (tau / lam)) - np.exp(-tau / lam))

params, cov = curve_fit(nelson_siegel, tau_vals, y_vals)
beta0, beta1, beta2, lam = params

tau_smooth = np.linspace(0.1, 30, 100)
y_smooth = nelson_siegel(tau_smooth, *params)
plt.figure(figsize = (10, 4))
plt.scatter(tau_vals, y_vals, color = "red")
plt.plot(tau_smooth, y_smooth)
plt.title("Interest Rate Curve based on Nelson-Siegel")
plt.xlabel("Time (years)")
plt.ylabel("Rate (%)")
plt.show()
