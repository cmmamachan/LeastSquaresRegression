import numpy as np 
def load_exam_data(): 
    midterm = np.array( [82,73,95,66,84,89,51,82,75,90,60,81,34,49,87], dtype=float ) 
    final = np.array( [76,83,89,76,79,73,62,89,77,85,48,69,51,25,74], dtype=float ) 
    X = midterm.reshape(-1, 1) 
    y = final 
    return X, y