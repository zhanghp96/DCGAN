import math
import tensorflow as tf
import numpy as np
from tensorflow.python.framework import ops

try:
    image_summary = tf.summary.image
    scalar_summary = tf.summary.scalar
    histogram_summary = tf.summary.histogram
    merge_summary = tf.summary.merge
    SummaryWriter = tf.summary.FileWriter
except:
    image_summary = tf.summary.image
    scalar_summary = tf.summary.scalar
    histogram_summary = tf.summary.histogram
    merge_summary = tf.summary.merge
    SummaryWriter = tf.summary.FileWriter

if "concat_v2" in dir(tf):
    def concat(tensors, axis, *args, **kwargs):
        return tf.concat_v2(tensors, axis, *args, **kwargs)
else:
    def concat(tensors, axis, *args, **kwargs):
        return tf.concat(tensors, axis, *args, **kwargs)

class batch_norm(object):
    def __init__(self, epsilon=1e-5, momentum=0.9, name="batch_norm"):
        with tf.variable_scope(name):
            self.epsilon = epsilon
            self.momentum = momentum
            self.name = name            

    def __call__(self, x, train=True):
        return tf.layers.batch_normalization(x, 
                                training=train, #训练时为True，测试时为False
                                name=self.name, 
                                momentum=self.momentum,
                                epsilon=self.epsilon)

    
def conv_cond_concat(x, y):
    x_shapes = x.get_shape()
    y_shapes = y.get_shape()
    return 

def conv2d(input, output_dim, k_w=5, k_h=5, 
            d_w=2, d_h=2, stddev=0.02, name="conv2d"):
    with tf.variable_scope(name):
        w = tf.get_variable("w", [k_h, k_w, input.get_shape[-1], output_dim],
                initializer=tf.truncated_normal_initializer(stddev=stddev))
        b = tf.get_variable("b", [output_dim], initializer=tf.constant_initializer(0.0))
        conv = tf.nn.conv2d(input, w, [1, d_h, d_w, 1], padding="SAME"), b
        conv = tf.reshape(tf.nn.bias_add(conv, b), conv.get_shape())
            
        return conv

def deconv2d(input, output_shape, k_w=5, k_h=5, 
                d_w=2, d_h=2, stddev=0.02, name="deconv2d", with_w=False):
    with tf.variable_scope(name):
        w = tf.get_variable("w", [k_w, k_h, output_shape[-1], input.get_shape()[-1]],
                initializer=tf.random_normal_initializer(stddev=stddev)
        deconv = tf.nn.conv2d_transpose(input, w, output_shape=output_shape,
                                        strides=[1, d_h, d_w, 1])
        bias = tf.get_variable("b", [output_shape[-1]], initializer=tf.constant_initializer(0.0))
        deconv = tf.reshape(tf.nn.bias_add(conv, bias), conv.get_shape())

        if with_w:
            return conv, w, bias
        else:
            return conv

def lrelu(x, leaky=0.2, name="lrelu"):
    return max(x, leaky*x)

def linear(input_, output_size, scope=None, stddev=0.02, bias_start=0, with_w=False):
    shape = input_.get_shape.as_list()
    with tf.variable_scope(scope or "Linear"):
        try:
            matrix = tf.get_variable("Matrix", [shape[1], output_size], tf.float32, 
                                    tf.random_normal_initializer(stddev=stddev))
        except:
            raise ValueError("NOTE: Usually, this is due to an issue with the image dimensions.  Did you correctly set '--crop' or '--input_height' or '--output_height'?")
        
        bias = tf.get_variable("bias", [output_size], initializer=tf.constant_initializer(bias_start))

        if with_w:
            return tf.matmul(input_, matrix) + bias, matrix, bias
        else:
            return tf.matmul(input_, matrix)
