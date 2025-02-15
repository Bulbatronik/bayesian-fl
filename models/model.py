import tensorflow as tf



def le_net_small(input_size, num_outputs):
    input_model = tf.keras.Input(shape=input_size)
    
    x = tf.keras.layers.Conv2D(filters=6, kernel_size=(3, 3), activation='relu')(input_model)
    x = tf.keras.layers.AveragePooling2D(pool_size=(2, 2))(x)

    x = tf.keras.layers.Conv2D(filters=16, kernel_size=(3, 3), activation='relu')(x)
    
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(40, activation='relu')(x)
    x = tf.keras.layers.Dense(20, activation='relu')(x)
    output = tf.keras.layers.Dense(num_outputs, activation='linear')(x)

    return tf.keras.models.Model(inputs=input_model, outputs=output, name='LeNetRadar_small')





def le_net_large(input_size, num_outputs):
    input_model = tf.keras.Input(shape=input_size)
    
    #x = tf.keras.layers.Conv2D(filters=6, kernel_size=(3, 3), activation='relu', padding="same")(input_model)
    x = tf.keras.layers.Conv2D(filters=6, kernel_size=(5, 5), activation='relu', padding="same")(input_model)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)

    #x = tf.keras.layers.Conv2D(filters=16, kernel_size=(3, 3), activation='relu')(x)
    x = tf.keras.layers.Conv2D(filters=16, kernel_size=(5, 5), activation='relu')(x) 
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
    
    # Comment this block
    #x = tf.keras.layers.Conv2D(filters=32, kernel_size=(3, 3), activation='relu', padding="same")(x)
    #x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(120, activation='relu')(x)
    x = tf.keras.layers.Dense(84, activation='relu')(x)

    output = tf.keras.layers.Dense(num_outputs, activation='linear')(x)

    return tf.keras.models.Model(inputs=input_model, outputs=output, name='LeNetRadar_large')




def con_model_radar(input_size, num_outputs):

    # Create Conv+FC model
    input_model = tf.keras.Input(shape=input_size)

    x = tf.keras.layers.Conv2D(16, 3, activation='relu')(input_model)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
    
    x = tf.keras.layers.Conv2D(32, 3, activation='relu')(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
    
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(32, activation='relu')(x)
    output = tf.keras.layers.Dense(num_outputs, activation='softmax')(x)

    return tf.keras.models.Model(inputs=input_model, outputs=output, name='cnn')
