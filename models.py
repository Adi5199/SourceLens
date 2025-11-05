from tensorflow.keras import Model
from tensorflow.keras.layers import (Input, Dense, Dropout, LSTM, GRU,
                                     Bidirectional, LayerNormalization,
                                     MultiHeadAttention, Conv1D,
                                     GlobalAveragePooling1D, Concatenate,
                                     TimeDistributed, Permute)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l1_l2
from utils import load_config

config = load_config()


def create_nbeats_model(input_shape, output_dim=1, lr=None):
    """Return a lightweight N-BEATS style model predicting a single step."""
    inputs = Input(shape=input_shape)
    x = inputs
    for _ in range(config["model_params"].get("nbeats", {}).get("stacks", 2)):
        block_in = x
        x = Dense(256, activation="relu")(x)
        x = Dense(256, activation="relu")(x)
        backcast = Dense(input_shape[-1])(x)
        x = block_in - backcast

    # Collapse the time dimension and predict one value
    x = GlobalAveragePooling1D()(x)
    out = Dense(output_dim)(x)

    model = Model(inputs, out)
    lr = lr or config["model_params"]["optimizer"]["learning_rate"]
    model.compile(optimizer=Adam(lr), loss="mse")
    return model

def create_transformer_model(input_shape, output_dim=1, lr=None):
    inputs = Input(shape=input_shape)
    x = Dense(input_shape[-1])(inputs)
    attn = MultiHeadAttention(num_heads=config["model_params"]["transformer"]["num_heads"],
                              key_dim=config["model_params"]["transformer"]["key_dim"])(x, x)
    x = LayerNormalization()(x + attn)
    ff = Dense(config["model_params"]["transformer"]["ff_units"], activation="relu")(x)
    ff = Dense(input_shape[-1])(ff)
    x = LayerNormalization()(x + ff)
    x = GlobalAveragePooling1D()(x)
    outputs = Dense(output_dim)(x)
    model = Model(inputs, outputs)
    lr = lr or config["model_params"]["optimizer"]["learning_rate"]
    model.compile(optimizer=Adam(lr), loss="mse")
    return model


def create_itransformer_model(input_shape, output_dim=1, lr=None):
    """iTransformer: attention over feature dimension."""
    inputs = Input(shape=input_shape)
    # Invert time/feature dimensions so attention operates across features.
    x = Permute((2, 1))(inputs)
    x = Dense(input_shape[0])(x)
    cfg = config["model_params"].get("itransformer", {})
    attn = MultiHeadAttention(
        num_heads=cfg.get("num_heads", 4),
        key_dim=cfg.get("key_dim", 64),
    )(x, x)
    x = LayerNormalization()(x + attn)
    ff = Dense(cfg.get("ff_units", 128), activation="relu")(x)
    ff = Dense(input_shape[0])(ff)
    x = LayerNormalization()(x + ff)
    x = GlobalAveragePooling1D()(x)
    outputs = Dense(output_dim)(x)
    model = Model(inputs, outputs)
    lr = lr or config["model_params"]["optimizer"]["learning_rate"]
    model.compile(optimizer=Adam(lr), loss="mse")
    return model

def create_temporal_fusion_model(input_shape, output_dim=1, lr=None):
    inputs = Input(shape=input_shape)
    # LSTM branch
    lstm = Bidirectional(LSTM(config["model_params"]["temporal_fusion"]["lstm_units"][0],
                               return_sequences=True,
                               kernel_regularizer=l1_l2(1e-5,1e-4),
                               recurrent_regularizer=l1_l2(1e-5,1e-4)))(inputs)
    lstm = LayerNormalization()(lstm)
    lstm = Dropout(config["model_params"]["temporal_fusion"]["dropout_rate"])(lstm)
    lstm = Bidirectional(LSTM(config["model_params"]["temporal_fusion"]["lstm_units"][1],
                               return_sequences=True))(lstm)
    lstm = LayerNormalization()(lstm)

    # GRU branch
    gru = Bidirectional(GRU(config["model_params"]["temporal_fusion"]["gru_units"][0],
                             return_sequences=True))(inputs)
    gru = LayerNormalization()(gru)
    gru = Dropout(config["model_params"]["temporal_fusion"]["dropout_rate"])(gru)
    gru = Bidirectional(GRU(config["model_params"]["temporal_fusion"]["gru_units"][1],
                             return_sequences=True))(gru)
    gru = LayerNormalization()(gru)

    # Conv1D branch
    conv = Conv1D(config["model_params"]["temporal_fusion"]["conv_filters"][0],
                  kernel_size=3, padding="same", activation="relu")(inputs)
    conv = LayerNormalization()(conv)
    conv = Dropout(config["model_params"]["temporal_fusion"]["dropout_rate"])(conv)
    conv = Conv1D(config["model_params"]["temporal_fusion"]["conv_filters"][1],
                  kernel_size=3, padding="same", activation="relu")(conv)
    conv = LayerNormalization()(conv)

    merged = Concatenate()([lstm, gru, conv])
    attn = MultiHeadAttention(num_heads=config["model_params"]["temporal_fusion"]["attention_heads"],
                              key_dim=config["model_params"]["temporal_fusion"]["attention_key_dim"])(merged, merged)
    x = LayerNormalization()(merged + attn)
    x = TimeDistributed(Dense(64, activation="relu"))(x)
    x = Dropout(0.2)(x)
    x = GlobalAveragePooling1D()(x)
    x = Dense(32, activation="relu", kernel_regularizer=l1_l2(1e-5,1e-4))(x)
    x = Dropout(0.2)(x)
    outputs = Dense(output_dim)(x)

    model = Model(inputs, outputs)
    lr = lr or config["model_params"]["optimizer"]["learning_rate"]
    model.compile(optimizer=Adam(lr), loss="mse")
    return model

def create_lightweight_model(input_shape, output_dim=1, lr=None):
    inputs = Input(shape=input_shape)
    x = LSTM(config["model_params"]["lightweight"]["lstm_units"][0],
             return_sequences=True)(inputs)
    x = Dropout(0.2)(x)
    x = LSTM(config["model_params"]["lightweight"]["lstm_units"][1])(x)
    x = Dense(16, activation="relu")(x)
    outputs = Dense(output_dim)(x)
    model = Model(inputs, outputs)
    lr = lr or config["model_params"]["optimizer"]["learning_rate"]
    model.compile(optimizer=Adam(lr), loss="mse")
    return model


def create_multi_output_model(input_shape, lr=None):
    inputs = Input(shape=input_shape)
    x = LSTM(config["model_params"].get("lightweight", {}).get("lstm_units", [64, 32])[0], return_sequences=False)(inputs)
    x = Dense(32, activation="relu")(x)
    out_open = Dense(1, name="open")(x)
    out_close = Dense(1, name="close")(x)
    model = Model(inputs, [out_open, out_close])
    lr = lr or config["model_params"]["optimizer"]["learning_rate"]
    model.compile(optimizer=Adam(lr), loss="mse")
    return model

def create_ensemble_model(input_shape, model_type="ensemble", n_models=3, output_dim=1, lr=None):
    models = []
    for _ in range(n_models):
        if model_type == "lightweight":
            m = create_lightweight_model(input_shape, output_dim, lr)
        elif model_type == "transformer":
            m = create_transformer_model(input_shape, output_dim, lr)
        elif model_type == "itransformer":
            m = create_itransformer_model(input_shape, output_dim, lr)
        elif model_type == "single":
            m = create_temporal_fusion_model(input_shape, output_dim, lr)
        elif model_type == "nbeats":
            m = create_nbeats_model(input_shape, output_dim, lr)
        else:
            m = create_temporal_fusion_model(input_shape, output_dim, lr)
        models.append(m)
    return models
