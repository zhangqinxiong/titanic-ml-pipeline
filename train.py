import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_decision_forests as tfdf

SEED = 1234

# 加载标准 Titanic 数据
train_df = pd.read_csv("input/train.csv")
serving_df = pd.read_csv("input/test.csv")

def preprocess(df):
    """特征预处理：清洗 Name，拆分 Ticket"""
    df = df.copy()

    # 把名字里的标点符号去掉，保留单词
    # "Braund, Mr. Owen Harris" → "Braund Mr Owen Harris"
    def normalize_name(x):
        return " ".join([v.strip(",()[].\"'") for v in x.split(" ")])

    # Ticket 的最后一个空格后面的部分 → 票号数字
    # "PC 17599" → "17599"
    def ticket_number(x):
        return x.split(" ")[-1]

    # Ticket 去掉最后一段 → 前缀
    # "PC 17599" → "PC"
    # "113503"  → "NONE" (纯数字无前缀)
    def ticket_item(x):
        items = x.split(" ")
        if len(items) == 1:
            return "NONE"
        return "_".join(items[0:-1])

    df["Name"] = df["Name"].apply(normalize_name)
    df["Ticket_number"] = df["Ticket"].apply(ticket_number)
    df["Ticket_item"] = df["Ticket"].apply(ticket_item)
    return df

preprocessed_train_df = preprocess(train_df)
preprocessed_serving_df = preprocess(serving_df)

# 定义模型要用哪些特征
input_features = list(preprocessed_train_df.columns)
input_features.remove("Ticket")       # 原始 Ticket 已被拆成两个新特征，丢掉
input_features.remove("PassengerId")  # ID 不参与训练
input_features.remove("Survived")     # 标签，不是特征
# 最终特征: Name, Pclass, Sex, Age, SibSp, Parch, Fare, Cabin, Embarked, Ticket_number, Ticket_item

def tokenize_names(features, labels=None):
    """把 Name 字符串拆成单词列表，TF-DF 原生支持 CATEGORICAL_SET 类型
       "Braund Mr Owen Harris" → ["Braund", "Mr", "Owen", "Harris"]
       树可以问：Name 包含 "Mr" 吗？→ 自动学到 Title 的效果
    """
    features["Name"] = tf.strings.split(features["Name"])
    return features, labels

# 将 pandas DataFrame 转为 TF Dataset
train_ds = tfdf.keras.pd_dataframe_to_tf_dataset(
    preprocessed_train_df, label="Survived").map(tokenize_names)
serving_ds = tfdf.keras.pd_dataframe_to_tf_dataset(
    preprocessed_serving_df).map(tokenize_names)

# ──────────────────────────────────────────────
# 单模型：用调过的超参，看 baseline
# ──────────────────────────────────────────────
model = tfdf.keras.GradientBoostedTreesModel(
    verbose=0,
    features=[tfdf.keras.FeatureUsage(name=n) for n in input_features],
    exclude_non_specified_features=True,  # 只使用上面定义的特征

    # 每个叶子节点最少 1 个样本（允许树生长得更深）
    min_examples=1,
    # 类别特征分裂时随机选候选（不是枚举所有，加速）
    categorical_algorithm="RANDOM",
    # 学习率，缩小每棵树对最终预测的贡献，防止单棵树过拟合
    shrinkage=0.05,
    # 斜切分裂：不是按单一特征切，而是多特征线性组合
    # 例如 0.7*Age + 0.3*Fare < 25 → 左，else → 右
    split_axis="SPARSE_OBLIQUE",
    sparse_oblique_normalization="MIN_MAX",
    sparse_oblique_num_projections_exponent=2.0,
    # 最多 2000 棵树（early_stopping 会提前停）
    num_trees=2000,
    random_seed=SEED,
)
model.fit(train_ds)

inspector = model.make_inspector()
evaluation = inspector.evaluation()
print(f"Single model - Accuracy: {evaluation.accuracy:.4f}  Loss: {evaluation.loss:.4f}")

# ──────────────────────────────────────────────
# 100 模型集成：每个模型用不同随机种子 + honest=True
# ──────────────────────────────────────────────
# honest=True 的原理：
# 每棵树在训练时，把数据分成两份：
#   70% → 用来找分裂、生长树结构
#   30% → 不参与生长，只用来算叶子节点的预测值
# 这样同一个数据不会既决定树结构又决定叶子值 → 减少过拟合
#
# 100 个不同种子的模型，概率取平均，进一步降低方差
# ──────────────────────────────────────────────
print("\nTraining 100-model ensemble with honest=True...")
predictions = None

for i in range(100):
    m = tfdf.keras.GradientBoostedTreesModel(
        verbose=0,
        features=[tfdf.keras.FeatureUsage(name=n) for n in input_features],
        exclude_non_specified_features=True,
        random_seed=i,     # 每个模型不同的种子，产生不同的随机性
        honest=True,       # 核心：防止过拟合
    )
    m.fit(train_ds)
    # 预测测试集，取正类概率（[:, 0] 是正类的概率）
    sub_preds = m.predict(serving_ds, verbose=0)[:, 0]
    if predictions is None:
        predictions = sub_preds
    else:
        predictions += sub_preds  # 累加概率
    if (i + 1) % 20 == 0:
        print(f"  {i+1}/100 done")

# 取平均概率
predictions /= 100

# 阈值 0.5 → 输出 0/1
kaggle_predictions = pd.DataFrame({
    "PassengerId": serving_df["PassengerId"],
    "Survived": (predictions >= 0.5).astype(int)
})
kaggle_predictions.to_csv("output/submission_tfdf.csv", index=False)
print(f"\nSubmission saved: output/submission_tfdf.csv")
print(f"Ensemble: 100 models, honest=True")
print(f"First 5 predictions:\n{kaggle_predictions.head()}")
