# Original implementation · COMP 551

Selected cells from [MiniProject1.ipynb](notebooks/MiniProject1.ipynb). These excerpts preserve the original code and depend on the notebook’s imports and state. Cell indices start at zero. For a standalone implementation, see [scratch.py](../scratch.py).

## One-hot encoding · cell 19

```python
def one_hot_encoding(df, categorical_cols):
   return pd.get_dummies(df, columns=categorical_cols, prefix=categorical_cols)

one_hot_encoded_df2 = one_hot_encoding(df2, d2_x_types)

summary = one_hot_encoded_df2.describe()
print(summary)
```

## Linear and logistic regression · cell 21

```python
class LinearRegression:
    def __init__(self, add_bias=True, learning_rate=.1, epsilon=1e-4, max_iters=1e5, verbose=True, batch_size=None):
        self.add_bias = add_bias
        self.learning_rate = learning_rate
        self.epsilon = epsilon         #to get the tolerance for the norm of gradients
        self.max_iters = max_iters     #maximum number of iteration of gradient descent
        self.verbose = verbose
        self.batch_size = batch_size
        self.W = None
        self.cost_list= []

    def fit(self, x, y):
        N, D = x.shape
        if self.add_bias:
            x = np.column_stack([x,np.ones(N)])
            D+=1
        self.W = np.zeros((D,y.shape[1]))

        if self.batch_size == None and self.max_iters == None:  #Analytical
            #alternatively: self.w = np.linalg.inv(x.T @ x)@x.T@y
            self.W = np.linalg.lstsq(x, y)[0]
        elif self.batch_size == None: #Full batch
            dw = np.inf
            t = 0
            while np.linalg.norm(dw) > self.epsilon and t < self.max_iters:
                X_batch = x
                y_batch = y
                y_pred = np.dot(X_batch, self.W)
                cost = self.cost_func(X_batch, y_batch, y_pred)
                self.cost_list.append(cost)
                dw = self.gradient(X_batch, y_batch, y_pred)
                self.W -= self.learning_rate * dw
                t += 1

                if self.verbose and (t%(self.max_iters/10)==0):
                    print(f"the cost after {t} iterations is {cost}")
        else: #Minibatch
            dw = np.inf
            t = 0

            while np.linalg.norm(dw) > self.epsilon and t < N:
                X_batch = x[t:t+self.batch_size, :]
                y_batch = y[t:t+self.batch_size, :]
                y_pred = np.dot(X_batch, self.W)
                cost = self.cost_func(X_batch, y_batch, y_pred)
                self.cost_list.append(cost)
                dw = self.gradient(X_batch, y_batch, y_pred)
                self.W -= self.learning_rate * dw
                t += self.batch_size

            if self.verbose:
                    print(f"the cost after {t} batch iteration is {cost}")


        if self.verbose:
            print(f'the weight found: {self.W}')

    def predict(self, x):
        N = x.shape[0]
        if self.add_bias:
            x = np.column_stack([x,np.ones(N)])
        yh = np.dot(x, self.W)
        return yh

    def cost_func(self, x, y, y_pred):
        return 1/(2*x.shape[0])*np.sum(np.square(y_pred - y))

    def gradient(self, x, y, y_pred):
        return 1/(2*x.shape[0]) * np.dot(x.T, y_pred-y)

    def accuracy(self, y, y_pred):
        correct = np.where(abs(y-y_pred) <= 1, 1, 0).sum().sum()
        acc = correct / y.size
        return acc


class LogisticRegression:

    def __init__(self, add_bias=True, learning_rate=.1, epsilon=1e-4, max_iters=1e5, verbose=True, batch_size=None):
        self.add_bias = add_bias
        self.learning_rate = learning_rate
        self.epsilon = epsilon         #to get the tolerance for the norm of gradients
        self.max_iters = max_iters     #maximum number of iteration of gradient descent
        self.verbose = verbose
        self.batch_size = batch_size
        self.W = None
        self.cost_list= []

    def fit(self, x, y):
        N, D = x.shape
        if self.add_bias:
            x = np.column_stack([x,np.ones(N)])
            D+=1
        self.W = np.zeros((D,y.shape[1]))

        if self.batch_size == None:
            dw = np.inf
            t = 0
            while np.linalg.norm(dw) > self.epsilon and t < self.max_iters:
                X_batch = x
                y_batch = y
                y_pred = self.logistic(np.dot(X_batch, self.W))
                cost = self.cost_func(X_batch, y_batch, self.W)
                self.cost_list.append(cost)
                dw = self.gradient(X_batch, y_batch, y_pred)
                self.W -= self.learning_rate * dw
                t += 1

                if self.verbose and (t%(self.max_iters/10)==0):
                    print(f"the cost after {t} iterations is {cost}")
        else:
            dw = np.inf
            t = 0

            while np.linalg.norm(dw) > self.epsilon and t < N:
                X_batch = x[t:t+self.batch_size, :]
                y_batch = y[t:t+self.batch_size, :]
                y_pred = self.logistic(np.dot(X_batch, self.W))
                cost = self.cost_func(X_batch, y_batch, self.W)
                self.cost_list.append(cost)
                dw = self.gradient(X_batch, y_batch, y_pred)
                self.W -= self.learning_rate * dw
                t += self.batch_size

                if self.verbose:
                    print(f"the cost after {t} iterations is {cost}")

        if self.verbose:
            print(f'the weight found: {self.W}')

    def predict(self, x):
        if x.ndim == 1:
            x = x[:, None]
        Nt = x.shape[0]
        if self.add_bias:
            x = np.column_stack([x,np.ones(Nt)])
        yh = self.logistic(np.dot(x,self.W)) >= 0.5
        return yh*1

    def logistic(self, z):
        return 1./ (1 + np.exp(-z))

    def gradient(self, x, y, y_pred):
        N, D = x.shape
        grad = np.dot(x.T, y_pred - y)/N
        return grad

    def cost_func(self, x, y, w):
        z = np.dot(x, w)
        J = np.mean(y * np.log1p(np.exp(-z)) + (1-y) * np.log1p(np.exp(z)))
        return J

    def accuracy(self, y, y_pred):
        correct = np.where(y == y_pred,1,0).sum();
        acc = correct / y.size
        return acc


# creating new DF without certain columns
def drop_col(dataset, columns):
  '''
  column example -> ["A", "C"]
  '''
  return dataset.drop(columns, axis=1)

#for corelation
def corr_map(matrix): #vars in the corr
    corr_matrix = matrix.corr()
    sn.heatmap(corr_matrix, annot=True)
    plt.show()

#for line and scatter plots
def scatter_line_graph_2d(scatter_x, scatter_y, line_x, line_y, scatter_color="red", line_color="blue", title="", xlabel="", ylable=""):
    plt.scatter(scatter_x, scatter_y, color=scatter_color)
    plt.plot(line_x, line_y, color=line_color)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylable)
    plt.show()

#for 2 scattter plots
def scatter_plot_graph_2d(scatter_x1, scatter_y1, scatter_x2, scatter_y2, scatter_color1="red", scatter_color2="blue", title="", xlabel="", ylable=""):
    plt.scatter(scatter_x1, scatter_y1, color=scatter_color1)
    plt.scatter(scatter_x2, scatter_y2, color=scatter_color2)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylable)
    plt.show()

#for plotting scatter plot with lines
def scatter_lines_graph_2d(scatter_x, scatter_y, x_vals, weights, scatter_color1="blue", title="", xlabel="", ylable=""):
    plt.scatter(scatter_x, scatter_y, color=scatter_color1)
    for t,w in enumerate(weights):
        plt.plot(x_vals, np.dot(w, x_vals.T), 'r-', alpha=t/len(weights), label=str(t))
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylable)
    plt.show()

#functions to split data with randomness
def train_test_split_random(df, num_of_output_col, train_percent, seed=123):
    np.random.seed(seed)
    perm = np.random.permutation(df.index)
    train_size = int(len(df) * train_percent)
    train_idx = perm[:train_size]
    test_idx = perm[train_size:]

    last_cols = -1*num_of_output_col

    train_x = df.loc[train_idx].iloc[:, :last_cols].values
    train_y = df.loc[train_idx].iloc[:, last_cols:].values
    test_x = df.loc[test_idx].iloc[:, :last_cols].values
    test_y = df.loc[test_idx].iloc[:, last_cols:].values

    return train_x, train_y, test_x, test_y

#functions to split data
def train_test_split(df, num_of_output_col, train_percent):
    last_cols = -1*num_of_output_col
    num_of_rows = int(df.shape[0]*train_percent)+1

    train_x = df.iloc[:num_of_rows, :last_cols].values
    train_y = df.iloc[:num_of_rows, last_cols:].values
    test_x = df.iloc[num_of_rows:, :last_cols].values
    test_y = df.iloc[num_of_rows:, last_cols:].values

    return train_x, train_y, test_x, test_y
```

## K nearest neighbors · cell 39

```python
class KNN:

  def __init__(self, K, X_train, Y_train) -> None:
    self.K = K
    self.X_train = X_train
    self.Y_train = Y_train

  def distance(self, x1, x2): # for classification
    return x1.size - np.sum((x1 == x2)*1)

  def predict_val(self, data_point): # helper function
    predictions = []
    for i in range(self.X_train.shape[0]):
      predictions.append((self.distance(self.X_train[i,:], data_point), self.Y_train[i, :][0]))

    predictions.sort()

    predictions_hm = {}

    for val in predictions[:self.K]:
      dist, res = val
      if res not in predictions_hm:
        predictions_hm[res] = 0
      predictions_hm[res] += 1

    best_prediction = None
    num_of_occ = 0
    for key in predictions_hm:
      if predictions_hm[key] > num_of_occ:
        num_of_occ = predictions_hm[key]
        best_prediction = key

    return best_prediction


  def predict(self, X_test):
    classification = []

    for data_point in X_test:
      classification.append(self.predict_val(data_point))

    return pd.DataFrame(classification)

  def accuracy(self, y, pred_y):
    return (y == pred_y).sum().sum()*1 / y.shape[0]
```
