### Naming of the .csv files
The name of each .csv file contains three parts:
- **'cls'**/**'ctc'**/**'fre'** indicates the classes：****accidental collisions****, ****intentional contacts****, or ****contact free****;
- **joint** means that the signals are the external torques measured by the robot joint torque sensors;
- **1 .. 7** indicates the number of the joint.

### Format of the .csv files
Each file contains an **N** by **M** matrix with delimiter **','**. **M** = 1024 is the length of the signals (1.024s with sampling rate 1kHz). **N** is the number of signal pieces, with **N** = 6960 for **'cls'**, **N** = 7583 for **'ctc'**, and **N** = 14098 for **'fre'**.

### Import and plot the signals in Python
#### Import data using the 'csv' module

```
  import csv
  import numpy as np
  
  with open('cls-joint-1.csv', newline='') as csv_file:
    data = np.array(list(csv.reader(csv_file, delimiter=","))).astype("float")
    print(np.shape(data))
```
  
#### Import data using Pandas
  
```
  import pandas as pd

  data = pd.read_csv('cls-joint-1.csv', header=None).values
```

#### Plot the signals
  
```
  import numpy as np
  import matplotlib.pyplot as plt
  
  t = np.arange(0, 0.001*np.shape(data)[1], 0.001)
  i = 353   # Select a signal piece
  plt.plot(t, data[i, :])
  plt.show()
```
  
### Import and plot the signals in MATLAB

```
  data = readmatrix('cls-joint-1.csv');
  Sz = size(data);
  i = 353;
  t = 0:0.001:0.001*(Sz(2)-1);
  plot(t, data(i, :));
```