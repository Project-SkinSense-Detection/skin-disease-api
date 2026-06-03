import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras.models import Model

# Custom Dense Layer
class CustomDense(Layer):
    def __init__(self, units=32, activation=None, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.activation = tf.keras.activations.get(activation)

    def build(self, input_shape):
        self.w = self.add_weight(
            name='weight',
            shape=(input_shape[-1], self.units),
            initializer=tf.random_normal_initializer(),
            trainable=True
        )

        self.b = self.add_weight(
            name='bias',
            shape=(self.units, ),
            initializer=tf.zeros_initializer(),
            trainable=True
        )

    def call(self, inputs):
        return self.activation(tf.matmul(inputs, self.w) + self.b)
    
# Custom Convolutional layer
class CustomConv(Layer):
    def __init__(self, kernel=3, filters=64, **kwargs):
        super(CustomConv, self).__init__(**kwargs)
        self.conv = tf.keras.layers.Conv2D(
            filters,
            (kernel, kernel), 
            padding='same'
        )
        self.bn = tf.keras.layers.BatchNormalization()

    def call(self, inputs, training=False):
        x = self.conv(inputs)
        x = self.bn(x, training=training)
        return tf.nn.relu(x)
    
# Custom Model
@tf.keras.utils.register_keras_serializable(package="ImageClassifierModel")
class ImageClassifierModel(Model):
    def __init__(self, num_classes=15, **kwargs):
        super(ImageClassifierModel, self).__init__(**kwargs)
        self.num_classes = num_classes
        self.rescale = tf.keras.layers.Rescaling(1./255)
        self.conv1 = CustomConv(filters=32)
        self.pool1 = tf.keras.layers.MaxPooling2D()

        self.conv2 = CustomConv(filters=64)
        self.pool2 = tf.keras.layers.MaxPooling2D()
        
        self.conv3 = CustomConv(filters=128)
        self.pool3 = tf.keras.layers.MaxPooling2D()
        
        self.conv4 = CustomConv(filters=256)
        self.pool4 = tf.keras.layers.MaxPooling2D()
        
        self.conv5 = CustomConv(filters=512)
        self.attention = tf.keras.layers.MultiHeadAttention(num_heads=4, key_dim=128)
        self.pool5 = tf.keras.layers.GlobalAveragePooling1D()

        self.dense1 = CustomDense(units=256, activation='relu')
        self.drop1 = tf.keras.layers.Dropout(0.2)
        self.dense2 = CustomDense(units=128, activation='relu')
        self.drop2 = tf.keras.layers.Dropout(0.2)
        self.dense3 = CustomDense(units=64, activation='relu')
        self.dense4 = CustomDense(units=32, activation='relu')
        
        self.classifier = CustomDense(num_classes)

    def call(self, inputs, training=False):
        x = self.rescale(inputs)
        
        x = self.conv1(x, training=training)
        x = self.pool1(x)
        x = self.conv2(x, training=training)
        x = self.pool2(x)
        x = self.conv3(x, training=training)
        x = self.pool3(x)
        x = self.conv4(x, training=training)
        x = self.pool4(x)
        x = self.conv5(x, training=training)
        
        batch_size = tf.shape(x)[0]
        h = tf.shape(x)[1]
        w = tf.shape(x)[2]
        c = tf.shape(x)[3]
        x_seq = tf.reshape(x, [batch_size, h*w, c])
        x = self.attention(query=x_seq, value=x_seq, training=training)
        x = self.pool5(x)
        
        x = self.dense1(x)
        x = self.drop1(x, training=training)
        x = self.dense2(x)
        x = self.drop2(x, training=training)
        x = self.dense3(x)
        x = self.dense4(x)
        return self.classifier(x)

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_classes": self.num_classes
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        return cls(**config)