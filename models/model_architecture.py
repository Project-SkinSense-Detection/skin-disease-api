import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras.models import Model
from tensorflow.keras.applications import EfficientNetB0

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
    
# # Custom Convolutional layer
# class CustomConv(Layer):
#     def __init__(self, kernel=3, filters=64, **kwargs):
#         super(CustomConv, self).__init__(**kwargs)
#         self.conv = tf.keras.layers.Conv2D(
#             filters,
#             (kernel, kernel), 
#             padding='same'
#         )
#         self.bn = tf.keras.layers.BatchNormalization()

#     def call(self, inputs, training=False):
#         x = self.conv(inputs)
#         x = self.bn(x, training=training)
#         return tf.nn.relu(x)
    
# Custom Model
@tf.keras.utils.register_keras_serializable(package="CustomEfficientNet")
class CustomEfficientNet(Model):
    def __init__(self, num_classes=15, include_top=False, freeze_base=True, **kwargs):
        super(CustomEfficientNet, self).__init__(**kwargs)
        self.num_classes = num_classes
        self.include_top = include_top
        self.freeze_base = freeze_base
        # 1. Base Pre-trained Model (EfficientNetB0)
        self.base_model = EfficientNetB0(
            input_shape=(224, 224, 3),
            include_top=include_top,
            weights='imagenet'
        )
        
        # Optionally freeze base layers during transfer learning
        if freeze_base:
            self.base_model.trainable = False
            
        # 2. Custom Classification Head
        self.avg_pool = tf.keras.layers.GlobalAveragePooling2D(name="avg_pool")
        self.dropout = tf.keras.layers.Dropout(0.2, name="top_dropout")
        self.classifier = CustomDense(num_classes, name="predictions")

    def call(self, inputs, training=False):
        # Pass inputs through EfficientNet base
        x = self.base_model(inputs, training=training)
        x = self.avg_pool(x)
        x = self.dropout(x, training=training)
        return self.classifier(x)


    def get_config(self):
        config = super().get_config()
        config.update({
            "num_classes": self.num_classes,
            "include_top": self.include_top,
            "freeze_base": self.freeze_base
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)