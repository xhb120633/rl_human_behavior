import pandas as pd
import json
import numpy as np
df = pd.read_csv("C:/Users/Hanbo/Documents/GitHub/rl_reasoning/data/c13k_data.csv")

# load json file
with open("C:/Users/Hanbo/Documents/GitHub/rl_reasoning/data/c13k_problems.json", "r") as f:
    data = json.load(f)

# 1. data preparation. Load choice13k problems
def preprocess_data(data):
    rows = []
    for question_id, options in data.items():
        # Extract and round probabilities and values
        p_A = [round(p, 5) for p, _ in options['A']]
        v_A = [round(v, 5) for _, v in options['A']]
        p_B = [round(p, 5) for p, _ in options['B']]
        v_B = [round(v, 5) for _, v in options['B']]
        
        # Calculate expected values using numpy dot product
        EV_A = round(np.dot(p_A, v_A), 4)
        EV_B = round(np.dot(p_B, v_B), 4)
        
        row = {
            'question_id': question_id,
            'p_A': p_A,
            'v_A': v_A,
            'p_B': p_B,
            'v_B': v_B,
            'EV_A': EV_A,
            'EV_B': EV_B
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    return df



data = preprocess_data(data)
# only keep df with the 'order' column as 'origin' and reset index
df = df[df['order'] == 'origin'].reset_index(drop=True)

data['bRate'] = df['bRate'].apply(lambda x: round(x, 4))
data['question_prompt'] = df['text']
# defune the type of each trial whether it's EV conflict or not
# if EV_A > EV_B, and then bRate is bigger than 0.5, then it's EV conflict; or if EV_A < EV_B, and then bRate is smaller than 0.5, then it's EV conflict; otherwise, it's not EV conflict
data['type'] = data.apply(lambda row: 'EV-conflict' if (row['EV_A'] > row['EV_B'] and row['bRate'] > 0.5) or (row['EV_A'] < row['EV_B'] and row['bRate'] < 0.5) else 'EV-congruent', axis=1)

#save the data to csv
data.to_csv("C:/Users/Hanbo/Documents/GitHub/rl_reasoning/data/c13k_data_for_evaluation.csv", index=False)

# if for all the problems predicting 0.5, what is the expected reward (1 - MSE)?
data['pred_0.5'] = 0.5
# calculate basd on MSE
data['mse_0.5'] = (data['bRate'] - data['pred_0.5'])**2
data['correct_reward_0.5'] = 1 - data['mse_0.5']

# average correct reward of data
print(data['correct_reward_0.5'].mean())

# add another column in data 'accuracy', which if EV_A is greater than EV_B, and bRate is smaller than 0.5, then accuracy is 1;
# or if ev_a is smaller than ev_b, and bRate is greater than 0.5, then accuracy is 1; otherwise, accuracy is 0
data['accuracy'] = data.apply(lambda row: 1 if (row['EV_A'] >= row['EV_B'] and row['bRate'] <= 0.5) or (row['EV_A'] <= row['EV_B'] and row['bRate'] >= 0.5) else 0, axis=1)

# average accuracy of data
print(data['accuracy'].mean())

# now calculate the expected reward given the accuracy
# if the accuracy is one, the correct reward is max(bRate, 1-bRate), if the accuracy is 0, the correct reward is 1-max(bRate, 1-bRate)
data['correct_reward'] = data.apply(lambda row: max(row['bRate'], 1-row['bRate']) if row['accuracy'] == 1 else 1-max(row['bRate'], 1-row['bRate']), axis=1)

# average correct reward of data
print(data['correct_reward'].mean())

# calculate an upper bound the for each quetsion the max reward the model can win is the same as above (just suppose every prediction is correct)
data['max_reward'] = data.apply(lambda row: max(row['bRate'], 1-row['bRate']), axis=1)

# average max reward of data
print(data['max_reward'].mean())

#get indexes of those accuracy is 0, and use these indexes to filter df
conflicted_indexes = data[data['accuracy'] == 0].index
conflicted_df = df.iloc[conflicted_indexes]

# if random predicting A or B, what is the expected reward?
conflicted_df['random_reward'] = conflicted_df.apply(lambda row: 0.5*row['bRate'] + 0.5*(1-row['bRate']), axis=1)

# for the conflicted_df, calculate the expected reward based on the 1-MSE
conflicted_df['mse_0.5'] = (conflicted_df['bRate'] - 0.5)**2
conflicted_df['correct_reward_0.5'] = 1 - conflicted_df['mse_0.5']

# average correct reward of conflicted_df
print(conflicted_df['correct_reward_0.5'].mean())

#save conflicted_df to csv
conflicted_df.to_csv("C:/Users/Hanbo/Documents/GitHub/rl_reasoning/data/c13k_data_EV_conflicted.csv", index=False)

#push filtered data to huggingface dataset
from datasets import Dataset

# Convert the DataFrame to a Hugging Face Dataset
dataset = Dataset.from_pandas(conflicted_df)

#push to hugging face hub
dataset.push_to_hub("xhb120633/c13k_data_EV_conflicted")


# calculate the max rewards for filtered data
conflicted_df['max_reward'] = conflicted_df.apply(lambda row: max(row['bRate'], 1-row['bRate']), axis=1)

# average max reward of conflicted_df
print(conflicted_df['max_reward'].mean())

# the mean max reward for all the problems
df['max_reward'] = df.apply(lambda row: max(row['bRate'], 1-row['bRate']), axis=1)
print(df['max_reward'].mean())



