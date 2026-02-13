"""
Sample Python script to verify the ML environment setup
Tests: NumPy, Pandas, Matplotlib, TensorFlow, and Keras
"""

# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import tensorflow as tf
# from tensorflow import keras

# def main():
#     print("=" * 60)
#     print("Python ML Environment Verification")
#     print("=" * 60)
    
#     # Check NumPy
#     print(f"\n✓ NumPy version: {np.__version__}")
#     arr = np.array([1, 2, 3, 4, 5])
#     print(f"  Sample array: {arr}")
#     print(f"  Mean: {np.mean(arr)}")
    
#     # Check Pandas
#     print(f"\n✓ Pandas version: {pd.__version__}")
#     df = pd.DataFrame({
#         'A': [1, 2, 3, 4, 5],
#         'B': [10, 20, 30, 40, 50]
#     })
#     print(f"  Sample DataFrame:\n{df.head()}")
    
#     # Check Matplotlib
#     print(f"\n✓ Matplotlib version: {plt.matplotlib.__version__}")
#     print("  Plotting capability available")
    
#     # Check TensorFlow
#     print(f"\n✓ TensorFlow version: {tf.__version__}")
#     print(f"  GPU Available: {tf.config.list_physical_devices('GPU')}")
    
#     # Check Keras
#     print(f"\n✓ Keras version: {keras.__version__}")
    
#     # Simple model test
#     print("\nBuilding a simple neural network...")
#     model = keras.Sequential([
#         keras.layers.Dense(10, activation='relu', input_shape=(5,)),
#         keras.layers.Dense(5, activation='relu'),
#         keras.layers.Dense(1)
#     ])
#     model.compile(optimizer='adam', loss='mse')
#     print("  Model summary:")
#     model.summary()
    
#     print("\n" + "=" * 60)
#     print("All packages are working correctly! 🎉")
#     print("=" * 60)

# if __name__ == "__main__":
#     main()



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

def normalizeRatings(Y, R):
    """
    Preprocess data by subtracting mean rating for every movie (every row).
    Only include real ratings R(i,j)=1.
    [Ynorm, Ymean] = normalizeRatings(Y, R) normalized Y so that each movie
    has a rating of 0 on average. Unrated moves then have a mean rating (0)
    Returns the mean rating in Ymean.
    """
    Ymean = (np.sum(Y*R,axis=1)/(np.sum(R, axis=1)+1e-12)).reshape(-1,1)
    Ynorm = Y - np.multiply(Ymean, R) 
    return(Ynorm, Ymean)

def load_precalc_params_small():

    file = open('./data/small_movies_X.csv', 'rb')
    X = np.loadtxt(file, delimiter = ",")

    file = open('./data/small_movies_W.csv', 'rb')
    W = np.loadtxt(file, delimiter = ",")

    file = open('./data/small_movies_b.csv', 'rb')
    b = np.loadtxt(file,delimiter = ",")
    b = b.reshape(1,-1)
    num_movies, num_features = X.shape
    num_users,_ = W.shape
    return(X, W, b, num_movies, num_features, num_users)
    
def load_ratings_small():
    file = open('./data/small_movies_Y.csv', 'rb')
    Y = np.loadtxt(file,delimiter = ",")

    file = open('./data/small_movies_R.csv', 'rb')
    R = np.loadtxt(file,delimiter = ",")
    return(Y,R)

def load_Movie_List_pd():
    """ returns df with and index of movies in the order they are in in the Y matrix """
    df = pd.read_csv('./data/small_movie_list.csv', header=0, index_col=0,  delimiter=',', quotechar='"')
    mlist = df["title"].to_list()
    return(mlist, df)


X, W, b, num_movies, num_features, num_users = load_precalc_params_small()
Y, R = load_ratings_small()

print("X shape:", X.shape)
print("W shape:", W.shape)
print("b shape:", b.shape)
print("Y shape:", Y.shape)
print("R shape:", R.shape)
print("Number of movies:", num_movies)
print("Number of features:", num_features)
print("Number of users:", num_users)


avg_rating = np.mean(Y[0, R[0,:] == 1])
print("Average rating for the first movie:", avg_rating)

def cofi_cost_func(X, Y, R, W, b, lambda_):

    nm = X.shape[0]
    nu = W.shape[0]
    J = 0

    for j in range(nu):
        w = W[j,:]
        b_j = b[:,j]
        for i in range(nm):
            r = R[i,j]
            y = Y[i,j]
            x = X[i,:]
            J += np.power((w @ x + b_j - y) * r, 2)
    J = J / 2

    # Add regularization
    J += (lambda_ / 2) * np.sum(np.power(W, 2))
    J += (lambda_ / 2) * np.sum(np.power(X, 2))
    return J

def cofi_cost_func_v(X, W, b, Y, R, lambda_):
    """
    Returns the cost for the content-based filtering
    Vectorized for speed. Uses tensorflow operations to be compatible with custom training loop.
    Args:
      X (ndarray (num_movies,num_features)): matrix of item features
      W (ndarray (num_users,num_features)) : matrix of user parameters
      b (ndarray (1, num_users)            : vector of user parameters
      Y (ndarray (num_movies,num_users)    : matrix of user ratings of movies
      R (ndarray (num_movies,num_users)    : matrix, where R(i, j) = 1 if the i-th movies was rated by the j-th user
      lambda_ (float): regularization parameter
    Returns:
      J (float) : Cost
    """
    j = (tf.linalg.matmul(X, tf.transpose(W)) + b - Y)*R
    J = 0.5 * tf.reduce_sum(j**2) + (lambda_/2) * (tf.reduce_sum(X**2) + tf.reduce_sum(W**2))
    return J

num_users_r = 4
num_movies_r = 5
num_features_r = 3

X_r = X[:num_movies_r, :num_features_r]
W_r = W[:num_users_r, :num_features_r]
b_r = b[0, :num_users_r].reshape(1, -1)
Y_r = Y[:num_movies_r, :num_users_r]
R_r = R[:num_movies_r, :num_users_r]

J = cofi_cost_func(X_r, Y_r, R_r, W_r, b_r, lambda_=0)
print("Cost function value (lambda=0):", J)

J = cofi_cost_func(X_r, Y_r, R_r, W_r, b_r, 1.5)
print("Cost function value (lambda=1.5):", J)

# =========================================


movieList, movieList_df = load_Movie_List_pd()

my_ratings = np.zeros(num_movies)          #  Initialize my ratings

# Check the file small_movie_list.csv for id of each movie in our dataset
# For example, Toy Story 3 (2010) has ID 2700, so to rate it "5", you can set
my_ratings[2700] = 5 

#Or suppose you did not enjoy Persuasion (2007), you can set
my_ratings[2609] = 2

# We have selected a few movies we liked / did not like and the ratings we
# gave are as follows:
my_ratings[929]  = 5   # Lord of the Rings: The Return of the King, The
my_ratings[246]  = 5   # Shrek (2001)
my_ratings[2716] = 3   # Inception
my_ratings[1150] = 5   # Incredibles, The (2004)
my_ratings[382]  = 2   # Amelie (Fabuleux destin d'Amélie Poulain, Le)
my_ratings[366]  = 5   # Harry Potter and the Sorcerer's Stone (a.k.a. Harry Potter and the Philosopher's Stone) (2001)
my_ratings[622]  = 5   # Harry Potter and the Chamber of Secrets (2002)
my_ratings[988]  = 3   # Eternal Sunshine of the Spotless Mind (2004)
my_ratings[2925] = 1   # Louis Theroux: Law & Disorder (2008)
my_ratings[2937] = 1   # Nothing to Declare (Rien à déclarer)
my_ratings[793]  = 5   # Pirates of the Caribbean: The Curse of the Black Pearl (2003)
my_rated = [i for i in range(len(my_ratings)) if my_ratings[i] > 0]

print('\nNew user ratings:\n')
for i in range(len(my_ratings)):
    if my_ratings[i] > 0 :
        print(f'Rated {my_ratings[i]} for  {movieList_df.loc[i,"title"]}');

# Reload ratings
Y, R = load_ratings_small()

# Add new user ratings to Y 
Y = np.c_[my_ratings, Y]

# Add new user indicator matrix to R
R = np.c_[(my_ratings != 0).astype(int), R]

# Normalize the Dataset
Ynorm, Ymean = normalizeRatings(Y, R)

print("\nYnorm shape:", Ynorm.shape)
print("Ymean shape:", Ymean.shape)
print("shape of Y:", Y.shape)
print("shape of R:", R.shape)

num_movies, num_users = Y.shape
num_features = 100

tf.random.set_seed(1234)
W = tf.Variable(tf.random.normal((num_users, num_features), dtype=tf.float64))
X = tf.Variable(tf.random.normal((num_movies, num_features), dtype=tf.float64))
b = tf.Variable(tf.random.normal((1, num_users), dtype=tf.float64))

optimizer = keras.optimizers.Adam(learning_rate=1e-1)

iterations = 200
lambda_ = 10

for iter in range(iterations):
    with tf.GradientTape() as tape:

        cost_value = cofi_cost_func_v(X, W, b, Ynorm, R, lambda_)
    
    grads = tape.gradient(cost_value, [X, W, b])
    optimizer.apply_gradients(zip(grads, [X, W, b]))

    if iter % 20 == 0:
        print(f"Iteration {iter}: cost = {cost_value:0.1f}")


p = np.matmul(X.numpy(), np.transpose(W.numpy())) + b.numpy()

#restore the mean
pm = p + Ymean

my_predictions = pm[:,0]

# sort predictions
ix = tf.argsort(my_predictions, direction='DESCENDING')

for i in range(17):
    j = ix[i]
    if j not in my_rated:
        print(f'Predicting rating {my_predictions[j]:0.2f} for movie {movieList[j]}')

print('\n\nOriginal vs Predicted ratings:\n')
for i in range(len(my_ratings)):
    if my_ratings[i] > 0:
        print(f'Original {my_ratings[i]}, Predicted {my_predictions[i]:0.2f} for {movieList[i]}')