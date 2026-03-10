# -*- coding: utf-8 -*-
"""
Created on Fri Aug  9 08:26:24 2024

@author: pathouli & neelm1010
"""
#https://colab.research.google.com/drive/1zYZ9ZaasZh3U-S5MW2UaSUbk5pGGRnMX
#https://www.kaggle.com/datasets/emineyetm/fuel-consumption
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import re

def clean_txt(var_in):
    tmp = var_in.lower()
    tmp = re.sub("[^A-Za-z0-9]++", "", tmp)
    return tmp

def read_pickle(path_in, name_in):
    import pickle
    the_data_t = pickle.load(open(path_in + name_in + ".pk", "rb"))
    return the_data_t

def write_pickle(obj_in, path_in, name_in):
    import pickle
    pickle.dump(obj_in, open(path_in + name_in + ".pk", "wb"))
   
the_path = "C:/Users/pathouli/data/"

the_data = pd.DataFrame()
with open(the_path + "data_new.csv") as fp:
    for line in fp:
        tmp = pd.DataFrame(line.split(",")).T
        the_data = pd.concat([the_data, tmp], ignore_index=True)

the_data.columns = the_data.iloc[0]
the_data = the_data[1:]
the_data = the_data[the_data.columns[:-2]]

stats = the_data.describe()

#write summary statsitics to excel
stats.to_csv(the_path + "stats.csv")

ft = ["Internal Combustion Engine (ICE)",
      "Plug-in Hybrid Electric Vehicle (PHEV)",
      "Mild Hybrid Electric Vehicle (MHEV)",
      "Hybrid Electric Vehicle (HEV)", "Petrol Electric",
      "Diesel Electric", "Diesel", "Petrol",
      "Electricity / Petrol", "Micro Hybrid"]

def filt_electric(var_in):
    if var_in in ft:
        return var_in
    else:
        return "false"
    
the_data["Powertrain"] = the_data[
    "Powertrain"].apply(filt_electric)

the_data = the_data[the_data["Powertrain"] != "false"]

the_data = the_data[(the_data["WLTP Imperial Combined"] != "0")]
the_data = the_data[(the_data["WLTP Imperial Combined"] != "")]
the_data = the_data[(the_data["WLTP CO2"] != "0")]
the_data = the_data[(the_data["WLTP CO2"] != "")]
the_data = the_data[(the_data["Emissions CO [mg/km]"] != "0")]
the_data = the_data[(the_data["Emissions CO [mg/km]"] != "")]

used_col = ["Manufacturer", "Model", "Transmission",
            "Manual or Automatic", "Engine Capacity",
            "Engine Power (Kw)", "WLTP Imperial Combined", "WLTP CO2",
            "Emissions CO [mg/km]", "Emissions NOx [mg/km]",
            "Noise Level dB(A)"]

#dictionary works off of a key, value pair,
str_col = ["Model", "Manufacturer", "Manual or Automatic",
           "Transmission"]

int_col = list(set(used_col) - set(str_col))
the_data[int_col] = the_data[int_col].astype(float)

the_data_final = the_data[used_col]

#EXERCISE DO THIS FOR ALL STRING COLUMNS
t_dict = dict()
from sklearn.preprocessing import LabelEncoder
for word in str_col:
    try:
        tmp_dict = dict()
        le = LabelEncoder()
        enc = le.fit_transform(the_data_final[word])
        t_dict[word] = {"enc": le, "values": enc}
        the_data_final[word] = enc
    except:
        print (word)
        pass

stat_t = the_data_final["Emissions CO [mg/km]"].describe()
def label_cov(var_in):
    if var_in <= stat_t["25%"]:
        return "low"
    elif var_in > stat_t["25%"] and var_in <= stat_t["50%"]:
        return "medium"
    else:
        return "high"

the_data_final["Emissions CO [mg/km]"] = the_data_final[
    "Emissions CO [mg/km]"].apply(label_cov)

#ave_val_fin = dict()
#ave_val_fin_mod = dict()
in_var = "Emissions CO [mg/km]"
at_var = "Engine Capacity"
ave_val_fin = pd.DataFrame()
ave_val_fin_mod = pd.DataFrame()
import numpy as np
for cm in the_data[at_var].unique():
    tmp = the_data[the_data[at_var] == cm]
    ave_val = np.mean(tmp[
        in_var])   
    #ave_val_fin[cm] = ave_val
    t_df = pd.DataFrame({
        "car_manu": cm,
        in_var: ave_val}, index=[0])
    ave_val_fin = pd.concat([ave_val_fin, t_df])
    for model in tmp.Model.unique():
        tmp = the_data[the_data.Model == model]
        ave_val = np.mean(tmp[
            in_var])
        t_df = pd.DataFrame({
            "car_manu": cm, "model": model,
            in_var: ave_val}, index=[0])
        ave_val_fin_mod = pd.concat([ave_val_fin_mod, t_df])
        #ave_val_fin_mod[model] = ave_val

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
model = RandomForestClassifier(
    n_estimators = 10, max_depth=500, random_state=0)

y = the_data_final['Emissions CO [mg/km]']
X = the_data_final.loc[:, the_data_final.columns != 'Emissions CO [mg/km]']
model.fit(X, y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42)

fi = pd.DataFrame(model.feature_importances_)
fi.index = the_data_final.loc[
    :, the_data_final.columns != 'Emissions CO [mg/km]'].columns
fi.columns = ["attribute"]

from sklearn.metrics import precision_recall_fscore_support
y_pred = model.predict(X_test)
model_perf = pd.DataFrame(precision_recall_fscore_support(
    y_test, y_pred, average='weighted'))
model_perf.index = ["precision", "recall", "accuracy", None]


#https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html

