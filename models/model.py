import tensorflow as tf
# initializer

def le_net(ii, input_size, num_outputs):
    input_model = tf.keras.Input(shape=input_size)
    x = tf.keras.layers.Conv2D(filters=8, kernel_size=(3, 3), activation='relu')(input_model)
    x = tf.keras.layers.AveragePooling2D(pool_size=(2, 2))(x)
    x = tf.keras.layers.Conv2D(filters=16, kernel_size=(3, 3), activation='relu')(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(40, activation='relu')(x)
    x = tf.keras.layers.Dense(20, activation='relu')(x)
    output = tf.keras.layers.Dense(num_outputs, activation='softmax')(x)

    return tf.keras.models.Model(inputs=input_model, outputs=output, name='LeNetRadar_{}'.format(ii))


def conv_net(ii, input_size, num_outputs):
    input_model = tf.keras.Input(shape=input_size)
    x = tf.keras.layers.Conv2D(filters=8, kernel_size=(3, 3), activation='relu')(input_model)
    x = tf.keras.layers.AveragePooling2D(pool_size=(2, 2))(x)
    x = tf.keras.layers.Conv2D(filters=16, kernel_size=(3, 3), activation='relu')(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(40, activation='relu')(x)
    x = tf.keras.layers.Dense(20, activation='relu')(x)
    output = tf.keras.layers.Dense(num_outputs, activation='linear')(x)

    return tf.keras.models.Model(inputs=input_model, outputs=output, name='LeNetRadar_{}'.format(ii))
"""
def conv_net(ii, input_size, num_outputs):

    # Create Conv+FC model
    input_model = tf.keras.Input(shape=input_size)
    x = tf.keras.layers.Conv2D(16, 3, activation='relu')(input_model)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = tf.keras.layers.Conv2D(32, 3, activation='relu')(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(32, activation='relu')(x)
    output = tf.keras.layers.Dense(num_outputs)(x)#, activation='softmax')(x)

    return tf.keras.models.Model(inputs=input_model, outputs=output, name='cnn_{}'.format(ii))
"""