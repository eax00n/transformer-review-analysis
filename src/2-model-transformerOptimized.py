import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import layers, Model, optimizers
import tensorflow as tf
import matplotlib.pyplot as plt

# 读取CSV文件
data = pd.read_csv('Musical_instruments_reviews.csv')

# 提取输入和标签
reviews = data['reviewText'].astype(str).values
ratings = data['overall'].values - 1  # 将评分转换为0-4的范围

# 划分数据集
x_train, x_temp, y_train, y_temp = train_test_split(
    reviews, ratings, train_size=6620, random_state=42, shuffle=True
)
x_valid, x_test, y_valid, y_test = train_test_split(
    x_temp, y_temp, test_size=1655, random_state=42, shuffle=True
)

# 数据预处理参数
vocab_size = 10000  # 增加词汇表大小
max_length = 250  # 增加最大序列长度
embedding_dim = 128  # 增加嵌入维度

# 分词器
tokenizer = Tokenizer(num_words=vocab_size, oov_token='<OOV>')
tokenizer.fit_on_texts(x_train)

# 序列填充
x_train_seq = tokenizer.texts_to_sequences(x_train)
x_valid_seq = tokenizer.texts_to_sequences(x_valid)
x_test_seq = tokenizer.texts_to_sequences(x_test)

x_train_pad = pad_sequences(x_train_seq, maxlen=max_length, truncating='post', padding='post')
x_valid_pad = pad_sequences(x_valid_seq, maxlen=max_length, truncating='post', padding='post')
x_test_pad = pad_sequences(x_test_seq, maxlen=max_length, truncating='post', padding='post')

# 位置编码
def positional_encoding(length, depth):
    depth = depth/2
    positions = np.arange(length)[:, np.newaxis]
    depths = np.arange(depth)[np.newaxis, :]/depth
    angle_rates = 1 / (10000**depths)
    angle_rads = positions * angle_rates
    pos_encoding = np.concatenate([np.sin(angle_rads), np.cos(angle_rads)], axis=-1)
    return tf.cast(pos_encoding, dtype=tf.float32)

# 多头注意力层
class MultiHeadAttention(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        assert d_model % self.num_heads == 0
        self.depth = d_model // self.num_heads
        self.wq = tf.keras.layers.Dense(d_model)
        self.wk = tf.keras.layers.Dense(d_model)
        self.wv = tf.keras.layers.Dense(d_model)
        self.dense = tf.keras.layers.Dense(d_model)

    def split_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, v, k, q, mask):
        batch_size = tf.shape(q)[0]
        q = self.wq(q)
        k = self.wk(k)
        v = self.wv(v)
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)
        scaled_attention, attention_weights = self.scaled_dot_product_attention(
            q, k, v, mask)
        scaled_attention = tf.transpose(scaled_attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(scaled_attention, (batch_size, -1, self.d_model))
        output = self.dense(concat_attention)
        return output, attention_weights

    def scaled_dot_product_attention(self, q, k, v, mask):
        matmul_qk = tf.matmul(q, k, transpose_b=True)
        dk = tf.cast(tf.shape(k)[-1], tf.float32)
        scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)
        if mask is not None:
            scaled_attention_logits += (mask * -1e9)
        attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)
        output = tf.matmul(attention_weights, v)
        return output, attention_weights

# 前馈神经网络
def point_wise_feed_forward_network(d_model, dff):
    return tf.keras.Sequential([
        tf.keras.layers.Dense(dff, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        tf.keras.layers.Dropout(0.3),  # 添加dropout
        tf.keras.layers.Dense(d_model)
    ])

# 编码器层
class EncoderLayer(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, dff, rate=0.3):  # 提高dropout率
        super(EncoderLayer, self).__init__()
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = point_wise_feed_forward_network(d_model, dff)
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = tf.keras.layers.Dropout(rate)
        self.dropout2 = tf.keras.layers.Dropout(rate)

    def call(self, x, training, mask):
        attn_output, _ = self.mha(x, x, x, mask)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        return out2

# 编码器
class Encoder(tf.keras.layers.Layer):
    def __init__(self, num_layers, d_model, num_heads, dff, input_vocab_size,
                 maximum_position_encoding, rate=0.3):  # 提高dropout率
        super(Encoder, self).__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.embedding = tf.keras.layers.Embedding(
            input_vocab_size, 
            d_model,
            embeddings_regularizer=tf.keras.regularizers.l2(0.001)  # 添加嵌入层正则化
        )
        self.pos_encoding = positional_encoding(maximum_position_encoding, 
                                                self.d_model)
        self.enc_layers = [EncoderLayer(d_model, num_heads, dff, rate) 
                           for _ in range(num_layers)]
        self.dropout = tf.keras.layers.Dropout(rate)

    def call(self, x, training=False, mask=None):
        seq_len = tf.shape(x)[1]
        x = self.embedding(x)
        x *= tf.math.sqrt(tf.cast(self.d_model, tf.float32))
        x += self.pos_encoding[:seq_len, :]
        x = self.dropout(x, training=training)
        for i in range(self.num_layers):
            x = self.enc_layers[i](x, training=training, mask=mask)
        return x

# 创建Transformer模型
def create_model(vocab_size, max_length, num_layers=3, d_model=128, num_heads=8, dff=256, rate=0.3):
    inputs = layers.Input(shape=(max_length,))
    mask = None
    encoder = Encoder(num_layers, d_model, num_heads, dff, 
                      vocab_size, max_length, rate)
    x = encoder(inputs, training=True, mask=mask)  # 修正为训练模式
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.5)(x)  # 提高dropout率
    x = layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = layers.Dropout(0.4)(x)  # 提高dropout率
    outputs = layers.Dense(5, activation='softmax')(x) 
    model = Model(inputs=inputs, outputs=outputs)
    return model

# 修正后的学习率调度器（确保返回float类型）
def learning_rate_scheduler(epoch, lr):
    if epoch < 5:
        return lr  # 前5个epoch保持初始学习率
    else:
        # 将Tensor转换为Python float
        return float(lr * tf.math.exp(-0.1).numpy())

# 实例化模型 - 增加模型复杂度
model = create_model(
    vocab_size=vocab_size,
    max_length=max_length,
    num_layers=3,  # 增加编码器层数
    d_model=embedding_dim,
    num_heads=8,  # 增加注意力头数
    dff=256,
    rate=0.3
)

# 编译模型
model.compile(
    optimizer=optimizers.Adam(learning_rate=0.0005),  # 降低初始学习率
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 模型摘要
model.summary()

# 训练模型
history = model.fit(
    x_train_pad, y_train,
    epochs=30,  # 增加训练轮次
    batch_size=32,
    validation_data=(x_valid_pad, y_valid),
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=5,  # 增加耐心值
            restore_best_weights=True
        ),
        tf.keras.callbacks.LearningRateScheduler(learning_rate_scheduler)  # 添加学习率调度器
    ]
)

# 评估模型
test_loss, test_acc = model.evaluate(x_test_pad, y_test)
print(f'Test accuracy: {test_acc:.4f}')

# 保存模型
model.save('transformer_review_model_optimized.keras')

# 绘制训练历史
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='lower right')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper right')
plt.tight_layout()
plt.savefig('training_history_optimized.png')