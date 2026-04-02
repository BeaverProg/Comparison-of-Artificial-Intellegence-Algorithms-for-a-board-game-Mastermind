This repository is used for storage of code for paper "Comparison of Artificial Intellegence Algorithms for a board game
Mastermind". Paper can be found on Google Drive with this link: https://drive.google.com/drive/folders/19HSLriqlZA5v8viL2-Gjof0fBIqR3qDi?usp=share_link

All the libraries used in the code are standard Python libraries and can be installed using pip install command. The code is written in Python 3.14 and should work on any platform with Python installed.


Instruction for running the experiments:
1) Run code Mastermind_Simulator.py → It will create 5000 random codes for P x C = 4 x 6 configuration
2) Run all other codes except Data_Count.py → They will run experiments for all algorithms and save all the data in .csv files
3) Run file Data_Count.py → It will output all the counted statistics and also save one combined summary CSV file named data_count_summary.csv
4) Run file Statistical_Importance.py → It will run statistical tests on the data and output the results in the terminal. It will also save the results in a .csv file named Statistical_Importance.csv
