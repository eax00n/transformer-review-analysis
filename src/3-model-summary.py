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

# 数据清洗：移除缺失值
data = data.dropna(subset=['reviewText', 'summary'])

# 提取输入和标签（使用summary作为目标文本）
reviews = data['reviewText'].astype(str).values
summaries = data['summary'].astype(str).values

# 为摘要添加开始和结束标记
summaries = ['<start> ' + s + ' <end>' for s in summaries]

# 划分数据集
x_train, x_temp, y_train, y_temp = train_test_split(
    reviews, summaries, train_size=6620, random_state=42, shuffle=True
)
x_valid, x_test, y_valid, y_test = train_test_split(
    x_temp, y_temp, test_size=1655, random_state=42, shuffle=True
)

# 数据预处理参数
vocab_size = 10000  # 词汇表大小
max_review_length = 250  # 评论最大长度
max_summary_length = 50  # 摘要最大长度（摘要通常较短）
embedding_dim = 128  # 嵌入维度

# 分词器（共享词汇表）
tokenizer = Tokenizer(num_words=vocab_size, oov_token='<OOV>', filters='')
# 拟合所有文本以构建完整词汇表
tokenizer.fit_on_texts(list(x_train) + list(y_train) + list(x_valid) + list(y_valid))

# 处理输入序列（评论）
x_train_seq = tokenizer.texts_to_sequences(x_train)
x_valid_seq = tokenizer.texts_to_sequences(x_valid)
x_test_seq = tokenizer.texts_to_sequences(x_test)

x_train_pad = pad_sequences(x_train_seq, maxlen=max_review_length, truncating='post', padding='post')
x_valid_pad = pad_sequences(x_valid_seq, maxlen=max_review_length, truncating='post', padding='post')
x_test_pad = pad_sequences(x_test_seq, maxlen=max_review_length, truncating='post', padding='post')

# 处理目标序列（摘要）
y_train_seq = tokenizer.texts_to_sequences(y_train)
y_valid_seq = tokenizer.texts_to_sequences(y_valid)
y_test_seq = tokenizer.texts_to_sequences(y_test)

# 解码器输入：用于训练的摘要序列（不含最后一个token）
decoder_input_train = pad_sequences(y_train_seq, maxlen=max_summary_length, truncating='post', padding='post')
decoder_input_valid = pad_sequences(y_valid_seq, maxlen=max_summary_length, truncating='post', padding='post')
decoder_input_test = pad_sequences(y_test_seq, maxlen=max_summary_length, truncating='post', padding='post')

# 解码器目标：偏移一位的摘要序列（不含第一个token）
decoder_target_train = np.roll(decoder_input_train, -1, axis=1)
decoder_target_valid = np.roll(decoder_input_valid, -1, axis=1)
decoder_target_test = np.roll(decoder_input_test, -1, axis=1)
# 将最后一位设为0（填充值）
decoder_target_train[:, -1] = 0
decoder_target_valid[:, -1] = 0
decoder_target_test[:, -1] = 0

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
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(d_model)
    ])

# 编码器层
class EncoderLayer(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, dff, rate=0.3):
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
                 maximum_position_encoding, rate=0.3):
        super(Encoder, self).__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.embedding = tf.keras.layers.Embedding(
            input_vocab_size, 
            d_model,
            embeddings_regularizer=tf.keras.regularizers.l2(0.001)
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

# 解码器层
class DecoderLayer(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, dff, rate=0.3):
        super(DecoderLayer, self).__init__()
        self.mha1 = MultiHeadAttention(d_model, num_heads)  # 自注意力
        self.mha2 = MultiHeadAttention(d_model, num_heads)  # 编码器-解码器注意力
        self.ffn = point_wise_feed_forward_network(d_model, dff)
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm3 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = tf.keras.layers.Dropout(rate)
        self.dropout2 = tf.keras.layers.Dropout(rate)
        self.dropout3 = tf.keras.layers.Dropout(rate)

    def call(self, x, enc_output, training, look_ahead_mask, padding_mask):
        # 自注意力（带前瞻掩码，防止关注未来token）
        attn1, attn_weights_block1 = self.mha1(x, x, x, look_ahead_mask)
        attn1 = self.dropout1(attn1, training=training)
        out1 = self.layernorm1(attn1 + x)
        
        # 编码器-解码器注意力
        attn2, attn_weights_block2 = self.mha2(enc_output, enc_output, out1, padding_mask)
        attn2 = self.dropout2(attn2, training=training)
        out2 = self.layernorm2(attn2 + out1)
        
        # 前馈网络
        ffn_output = self.ffn(out2)
        ffn_output = self.dropout3(ffn_output, training=training)
        out3 = self.layernorm3(ffn_output + out2)
        
        return out3, attn_weights_block1, attn_weights_block2

# 解码器
class Decoder(tf.keras.layers.Layer):
    def __init__(self, num_layers, d_model, num_heads, dff, target_vocab_size,
                 maximum_position_encoding, rate=0.3):
        super(Decoder, self).__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.embedding = tf.keras.layers.Embedding(target_vocab_size, d_model)
        self.pos_encoding = positional_encoding(maximum_position_encoding, d_model)
        self.dec_layers = [DecoderLayer(d_model, num_heads, dff, rate) 
                           for _ in range(num_layers)]
        self.dropout = tf.keras.layers.Dropout(rate)

    def call(self, x, enc_output, training=False, look_ahead_mask=None, padding_mask=None):
        seq_len = tf.shape(x)[1]
        attention_weights = {}
        x = self.embedding(x)
        x *= tf.math.sqrt(tf.cast(self.d_model, tf.float32))
        x += self.pos_encoding[:seq_len, :]
        x = self.dropout(x, training=training)
        for i in range(self.num_layers):
            # 明确指定所有参数的关键字参数传递方式
            x, block1, block2 = self.dec_layers[i](
                x=x, 
                enc_output=enc_output, 
                training=training,
                look_ahead_mask=look_ahead_mask,
                padding_mask=padding_mask
            )
            attention_weights[f'decoder_layer{i+1}_block1'] = block1
            attention_weights[f'decoder_layer{i+1}_block2'] = block2
        return x, attention_weights

# 创建Transformer文本生成模型（修改自原函数）
def create_model(vocab_size, max_review_length, max_summary_length, 
                num_layers=3, d_model=128, num_heads=8, dff=256, rate=0.3):
    # 编码器输入（评论）
    encoder_inputs = layers.Input(shape=(max_review_length,))
    # 解码器输入（摘要）
    decoder_inputs = layers.Input(shape=(max_summary_length,))
    
    # 编码器
    encoder = Encoder(num_layers, d_model, num_heads, dff, 
                      vocab_size, max_review_length, rate)
    enc_output = encoder(encoder_inputs, training=True)
    
    # 解码器 - 确保training参数是布尔值
    decoder = Decoder(num_layers, d_model, num_heads, dff,
                     vocab_size, max_summary_length, rate)
    dec_output, _ = decoder(
        x=decoder_inputs,
        enc_output=enc_output,
        training=True,  # 确保这是布尔值
        look_ahead_mask=None,
        padding_mask=None
    )
    
    # 输出层（预测下一个token）
    outputs = layers.Dense(vocab_size, activation='softmax')(dec_output)
    
    # 构建模型
    model = Model(inputs=[encoder_inputs, decoder_inputs], outputs=outputs)
    return model

# 学习率调度器（保持不变）
def learning_rate_scheduler(epoch, lr):
    if epoch < 5:
        return lr
    else:
        return float(lr * tf.math.exp(-0.1).numpy())

# 实例化模型
model = create_model(
    vocab_size=vocab_size,
    max_review_length=max_review_length,
    max_summary_length=max_summary_length,
    num_layers=3,
    d_model=embedding_dim,
    num_heads=8,
    dff=256,
    rate=0.3
)

# 编译模型（使用稀疏分类交叉熵，因为目标是整数索引）
model.compile(
    optimizer=optimizers.Adam(learning_rate=0.0005),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 模型摘要
model.summary()

# 训练模型
history = model.fit(
    [x_train_pad, decoder_input_train], decoder_target_train,
    epochs=30,
    batch_size=32,
    validation_data=([x_valid_pad, decoder_input_valid], decoder_target_valid),
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=5,
            restore_best_weights=True
        ),
        tf.keras.callbacks.LearningRateScheduler(learning_rate_scheduler)
    ]
)

# 评估模型
test_loss, test_acc = model.evaluate([x_test_pad, decoder_input_test], decoder_target_test)
print(f'Test accuracy: {test_acc:.4f}')

# 保存模型
model.save('transformer_summarization_model.keras')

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
plt.savefig('summarization_training_history.png')

