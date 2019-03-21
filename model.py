import os
import tensorflow as tf
import numpy as np
from glob import glob

from ops import *
from utils import *

def conv_out_size_same(size, stride):
    return int(math.ceil(float(size) / float(stride)))

class DCGAN(object):
    def __init__(self, input_height=128, input_width=128, crop=True,
                batch_size=64, sample_num=64, output_height=64, output_width=64, 
                y_dim=None, z_dim=100, gf_dim=64, df_dim=64,
                gfc_dim=1024, dfc_dim=1024, c_dim=3, dataset_name="default",
                data_dir='./data', input_fname_pattern='*.jpg', checkpoint_dir=None, sample_dir=None):
        self.sess = sess
        self.crop = crop

        self.batch_size = batch_size
        self.sample_num = sample_num

        self.y_dim = y_dim
        self.z_dim = z_dim

        self.gf_dim = gf_dim
        self.df_dim = df_dim

        self.gfc_dim = gfc_dim
        self.dfc_dim = dfc.dim

        self.input_height = input_height
        self.input_width = input_width

        self.g_bn0 = batch_norm(name="g_bn0")
        self.g_bn1 = batch_norm(name="g_bn1")
        self.g_bn2 = batch_norm(name="g_bn2")
        if not self.y_dim:
            self.g_bn3 = batch_norm(name='g_bn3')

        self.d_bn1 = batch_norm(name='d_bn1')
        self.d_bn2 = batch_norm(name='d_bn2')
        if not self.y_dim:
            self.d_bn3 = batch_norm(name='d_bn3')
        

        if dataset_name == 'mnist':
            self.data_X, self.data_Y = self.load_mnist
            self.c_dim = self.data_X[0].shape[-1]
        else:
            data_path = os.path.join(self.data_dir, self.data_name, self.input_fname_pattern)
            self.data = glob(data_path) #data store the dir
            if len(self.data) == 0:
                raise Exception("[!]No data found in '" + data_path + "'")
            np.random.shuffle(self.data)
            imreadImg = imread(self.data[0])
            if len(imreadImg.shape) >= 3:
                self.c_dim = self.data[0].shape[-1]
            else:
                c_dim = 1
            if len(self.data) < self.batch_size:
                raise Exception("[!]Enter dataset size is lenn than the configured batch size")
        

        self.grayscale = (self.c_dim == 1)        
        self.build_model()


    def build_model(self):
        if self.y_dim:
            self.y = tf.placeholder(tf.float32, [self.batch_size, self.y_dim], name="y")
        else:
            self.y = None
        if self.crop:
            image_dims = [self.output_height, self.output_width, self.c_dim]
        else:
            image_dims = [self.input_height, self.input_width, self.c_dim]

        self.inputs = tf.placeholder(
            tf.float32, [self.batch_size] + image_dims, name="real_image")

        inputs = self.inputs

        self.z = tf.placeholder(tf.float32, [None, self.z_dim], name="z")
        self.z_sum = histogram_summary("z", self.z)

        self.G                  = genarator(self.z, self.y)
        self.D, self.D_logits   = discriminator(input, self.y, reuse=False)     #real image
        self.sampler            = self.sampler(self.z, self.y)
        self.D_, self.D_logits_ = discriminator(self.G, self.y, reuse=True)     #fake image

        self.d_sum = histogram_summary("d", self.D)
        self.d_sum__ = histogram_summary("d_", self.D_)
        self.G_sum = image_summary("G", self.G)

        def sigmoid_cross_entropy_with_logits(x, y):
            try:
                return tf.nn.sigmoid_cross_entropy_with_logits(logits=x, labels==y)
            except:
                return tf.nn.sigmoid_cross_entropy_with_logits(logits=x, targets=y)
        self.d_loss_real = tf.reduce_mean(
            sigmoid_cross_entropy_with_logits(self.D_logits, tf.ones_like(self.D)))     #ideal dis, record real as label 1
        self.d_loss_fake = tf.reduce_mean(
            sigmoid_cross_entropy_with_logits(self.D_logits_, tf.zeros_like(self.D_)))  #ideal dis, record fake as label 0
        self.g_loss = tf.reduce_mean(
            sigmoid_cross_entropy_with_logits(self.D_logits_, tf.ones_like(self.D_)))   #ideal gen, gen fake to label 1(real)

        self.d_loss_real_sum = scalar_summary("d_loss_real", self.d_loss_real)
        self.d_loss_fake_sum = scalar_summary("d_loss_fake", self.d_loss_fake)
        
        self.d_loss = self.d_loss_real + self.d_loss_fake

        self.d_loss_sum = scalar_summary("d_loss", self.d_loss)
        self.g_loss_sum = scalar_summary("g_loss", self.g_loss)

        t_vars = tf.trainable_variables()
        self.d_vars = [for var in t_vars if 'd_' in var.name]
        self.g_vars = [for var in t_vars if 'g_' in var.name]

        self.saver = tf.train.Saver


    def generator(self, z, y=None):
        with tf.variable_scope("generator") as scope:
            if not self.y_dim:
                #size
                s_h, s_w = self.output_height, self.output_width
                s_h2, s_w2 = conv_out_size_same(s_h, 2)
                s_h4, s_w4 = conv_out_size_same(s_h2, 2)
                s_h8, s_w8 = conv_out_size_same(s_h4, 2)
                s_h16, s_w16 = conv_out_size_same(s_h8, 2)

                # z and reshape
                z_, self.z_w, self.z_b = linear(z, self.gf_dim*8*s_h16*s_w16, "g_h0_lin", with_w=True)

                self.h0, self.h0_w, self.h0_b = tf.reshape(z_, [-1, s_h16, s_w16, gf_dim*8])
                h0 = tf.nn.relu(self.g_bn0(self.h0))

                self.h1 ,self.h1_w, self.h1_b = deconv2d(h0, [self.batch_size, s_h8, s_w8, 
                        self.gf_dim*4], name="h1", with_w=True)
                h1 = tf.nn.relu(self.g_bn1(self.h1))

                self.h2, self.h2_w, self.h2_b = deconv2d(h1, [self.batch_size, s_h4, s_w4, 
                        self.gf_dim*2], name="h2", with_w=True)
                h2 = tf.nn.relu(self.g_bn2(self.b2))

                self.h3, self.h3_w, self.h3_b = deconv2d(h2, [self.batch_size, s_h2, s_w2, 
                        self.gf_dim], name="h3", with_w=True)
                h3 = tf.nn.relu(self.h3)

                self.h4, self.h4_w, self.h4_b = deconv2d(h3, [self.batch_size, s_h, s_w, 
                        self.c_dim], name="h4", with_w=True)
                
                return tf.nn.tanh(h4)

            else:
                pass


    def discriminator(self, image, y=None, reuse=False):
        with tf.variable_scope("discriminator") as scope:
            if reuse:
                scope.reuse_variables()
            
            if not self.y_dim:
                h0 = lrelu(conv2d(image, self.df_dim, name="d_h0_conv"))
                h1 = lrelu(self.d_bn1(conv2d(h0, self.df_dim*2, name='d_h1_conv')))
                h2 = lrelu(self.d_bn2(conv2d(h1, self.df_dim*4, name='d_h2_conv')))
                h3 = lrelu(self.d_bn3(conv2d(h2, self.df_dim*8, name='d_h3_conv')))
                h4 = linear(tf.reshape(h3, [self.batch_size, -1]), 1, 'd_h4_lin')
            
                return tf.nn.sigmoid(h4), h4

            else:
                yb = tf.reshape(y, [self.batch_size, 1, 1, self.y_dim])
                x = conv_cond_concat(image, yb)

                h0 = lrelu(conv2d(x, self.c_dim + self.y_dim, name='d_h0_conv'))
                h0 = conv_cond_concat(h0, yb)

                h1 = lrelu(self.d_bn1(conv2d(h0, self.df_dim + self.y_dim, name='d_h1_conv')))
                h1 = tf.reshape(h1, [self.batch_size, -1])      
                h1 = concat([h1, y], 1)
        
                h2 = lrelu(self.d_bn2(linear(h1, self.dfc_dim, 'd_h2_lin')))
                h2 = concat([h2, y], 1)

                h3 = linear(h2, 1, 'd_h3_lin')
        
                return tf.nn.sigmoid(h3), h3

    def train(self, config):
        pass

    def sampler(self, z, y=None):
        pass

    def load_mnist(self):
        data_dir = os.path.join(self.data_dir, self.dataset_name)
    
        fd = open(os.path.join(data_dir,'train-images-idx3-ubyte'))
        loaded = np.fromfile(file=fd,dtype=np.uint8)
        trX = loaded[16:].reshape((60000,28,28,1)).astype(np.float)

        fd = open(os.path.join(data_dir,'train-labels-idx1-ubyte'))
        loaded = np.fromfile(file=fd,dtype=np.uint8)
        trY = loaded[8:].reshape((60000)).astype(np.float)

        fd = open(os.path.join(data_dir,'t10k-images-idx3-ubyte'))
        loaded = np.fromfile(file=fd,dtype=np.uint8)
        teX = loaded[16:].reshape((10000,28,28,1)).astype(np.float)

        fd = open(os.path.join(data_dir,'t10k-labels-idx1-ubyte'))
        loaded = np.fromfile(file=fd,dtype=np.uint8)
        teY = loaded[8:].reshape((10000)).astype(np.float)

        trY = np.asarray(trY)
        teY = np.asarray(teY)
    
        X = np.concatenate((trX, teX), axis=0)
        y = np.concatenate((trY, teY), axis=0).astype(np.int)
    
        seed = 547
        np.random.seed(seed)
        np.random.shuffle(X)
        np.random.seed(seed)
        np.random.shuffle(y)
    
        y_vec = np.zeros((len(y), self.y_dim), dtype=np.float)
        for i, label in enumerate(y):
        y_vec[i,y[i]] = 1.0
    
        return X/255.,y_vec