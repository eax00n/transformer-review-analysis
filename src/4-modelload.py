import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 配置参数（必须与训练时保持一致）
vocab_size = 10000
max_review_length = 250
max_summary_length = 50
embedding_dim = 128

# 加载已训练的模型
model = tf.keras.models.load_model('transformer_summarization_model.keras')

# 重新创建与训练时相同的分词器
# 注意：需要使用与训练时相同的文本数据来拟合分词器
# 这里我们加载原始数据来重新构建词汇表
data = pd.read_csv('Musical_instruments_reviews.csv')
data = data.dropna(subset=['reviewText', 'summary'])
reviews = data['reviewText'].astype(str).values
summaries = data['summary'].astype(str).values
summaries = ['<start> ' + s + ' <end>' for s in summaries]

# 重建分词器
tokenizer = Tokenizer(num_words=vocab_size, oov_token='<OOV>', filters='')
tokenizer.fit_on_texts(list(reviews) + list(summaries))

# 定义生成摘要的函数
def generate_summary(review_text):
    # 预处理输入评论
    review_seq = tokenizer.texts_to_sequences([review_text])
    review_pad = pad_sequences(review_seq, maxlen=max_review_length, 
                              truncating='post', padding='post')
    
    # 初始化解码器输入
    start_token = tokenizer.word_index.get('<start>', 1)
    decoder_input = tf.expand_dims([start_token], 0)
    
    summary = []
    for _ in range(max_summary_length):
        # 预测下一个token
        predictions = model([review_pad, decoder_input], training=False)
        predictions = predictions[:, -1:, :]  # 取最后一个时间步
        
        # 贪心解码：选择概率最高的token
        predicted_id = tf.argmax(predictions, axis=-1).numpy()[0][0]
        
        # 如果遇到结束标记，停止生成
        if predicted_id == tokenizer.word_index.get('<end>', 2):
            break
            
        # 将预测的token添加到结果
        summary.append(predicted_id)
        
        # 更新解码器输入
        decoder_input = tf.concat([decoder_input, tf.expand_dims([predicted_id], 0)], axis=-1)
    
    # 将token转换回文本
    reverse_word_index = dict([(value, key) for (key, value) in tokenizer.word_index.items()])
    generated_summary = ' '.join([reverse_word_index.get(i, '<OOV>') for i in summary])
    return generated_summary

# 示例评论
sample_reviews = [
    "This guitar is amazing! The sound quality is incredible and it's very easy to play. "
    "I've been playing for years and this is by far the best instrument I've ever owned.",
    
    "The trumpet has a beautiful tone, but it's a bit heavy for long practice sessions. "
    "Overall, it's a great product for intermediate players.",
    
    "Not satisfied with this drum set. The cymbals sound cheap and the bass drum pedal broke after a month. "
    "Would not recommend for serious musicians."
]

# 生成并打印摘要
for i, review in enumerate(sample_reviews):
    print(f"评论 {i+1}: {review}\n")
    summary = generate_summary(review)
    print(f"生成的摘要 {i+1}: {summary}\n")