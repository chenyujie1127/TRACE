import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from queue import Queue
import math

from dgl.nn.pytorch import NNConv

from dgl.nn import GATConv, RelGraphConv
from dgl.nn.pytorch.conv import GraphConv as GCNConv, GATConv, GINConv
from dgl.nn.pytorch.glob import AvgPooling, SumPooling
from dgl.nn import WeightAndSum, GlobalAttentionPooling, Set2Set
from torch.nn import Linear, Sequential, ReLU, BatchNorm1d as BN
from collections import defaultdict
from torch.distributions.relaxed_bernoulli import RelaxedBernoulli, LogitRelaxedBernoulli
from scipy.sparse import csr_matrix
from utils.loss_utils import FocalLoss
from torch_scatter import scatter_add, scatter_max,scatter_min

BOS, EOS, PAD, MASK = '[BOS]', '[EOS]', '[PAD]', '[MASK]'

VERY_SMALL_NUMBER = 1e-12
INF = 1e20
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from copy import deepcopy
from numbers import Number
from torch.autograd import Variable
import os.path as osp
import numpy as np

VERY_SMALL_NUMBER = 1e-12
np.random.seed(42)


def normalize_adj(mx):
    rowsum = mx.sum(1)
    r_inv_sqrt = torch.pow(rowsum, -0.5).flatten()
    r_inv_sqrt[torch.isinf(r_inv_sqrt)] = 0.
    r_mat_inv_sqrt = torch.diag(r_inv_sqrt)
    return torch.mm(torch.mm(mx, r_mat_inv_sqrt).transpose(-1, -2), r_mat_inv_sqrt)

class MPNN(nn.Module):

    def __init__(self, node_in_feats, edge_in_feats, hidden_feats = 64,
                 num_step_message_passing = 3, num_step_set2set = 3, num_layer_set2set = 1,
                 readout_feats = 1024):
        
        super(MPNN, self).__init__()

        self.project_node_feats = nn.Sequential(
            nn.Linear(node_in_feats, hidden_feats), nn.ReLU()
        )
        
        self.num_step_message_passing = num_step_message_passing
        
        edge_network = nn.Linear(edge_in_feats, hidden_feats * hidden_feats)
        
        self.gnn_layer = NNConv(
            in_feats = hidden_feats,
            out_feats = hidden_feats,
            edge_func = edge_network,
            aggregator_type = 'sum'
        )
        
        self.activation = nn.ReLU()
        
        self.gru = nn.GRU(hidden_feats, hidden_feats)

        self.readout = Set2Set(input_dim = hidden_feats * 2,
                               n_iters = num_step_set2set,
                               n_layers = num_layer_set2set)

        self.sparsify = nn.Sequential(
            nn.Linear(hidden_feats * 4, readout_feats), nn.PReLU()
        )
             
    def forward(self, g):
        
        node_feats = g.ndata['features']  
        edge_feats = g.edata['features']     

        node_feats = self.project_node_feats(node_feats) 
        hidden_feats = node_feats.unsqueeze(0)        

        node_aggr = [node_feats]
        for _ in range(self.num_step_message_passing):
            node_feats = self.activation(self.gnn_layer(g, node_feats, edge_feats)).unsqueeze(0) 
            node_feats, hidden_feats = self.gru(node_feats, hidden_feats)  
            node_feats = node_feats.squeeze(0)  

        node_aggr.append(node_feats)
        node_aggr = torch.cat(node_aggr, 1)
        
        readout = self.readout(g, node_aggr)
        graph_feats = self.sparsify(readout)
        
        return node_feats, graph_feats

class GraphLearner(nn.Module):
    def __init__(self, params) -> None:
        super(GraphLearner, self).__init__()
        self.input_size = params.input_size
        self.hidden_size = params.embed_dim
        self.num_pers = params.num_pers
        self.metric_type = params.metric_type
        self.graph_type = params.graph_type
        self.feature_denoise = params.feature_denoise
        self.top_k = 10
        self.epsilon = 0.3

        if params.metric_type == 'attention':
            self.linear_sims = nn.ModuleList([nn.Linear(self.input_size, params.hidden_size, bias=False) for _ in range(params.num_pers)])
            print('[ Multi-perspective {} GraphLearner: {} ]'.format(params.metric_type, params.num_pers))
        elif params.metric_type == 'weighted_cosine':
            self.weight_tensor = torch.Tensor(params.num_pers, self.input_size)
            self.weight_tensor = nn.Parameter(nn.init.xavier_uniform_(self.weight_tensor))
            print('[ Multi-perspective {} GraphLearner: {} ]'.format(params.metric_type, params.num_pers))
        elif params.metric_type == 'gat_attention':
            self.linear_sims1 = nn.ModuleList([nn.Linear(self.input_size, 1, bias=False) for _ in range(params.num_pers)])
            self.linear_sims2 = nn.ModuleList([nn.Linear(self.input_size, 1, bias=False) for _ in range(params.num_pers)])
            self.leakyrelu = nn.LeakyReLU(0.2)
            print('[ GAT_Attention GraphLearner]')
        elif params.metric_type == 'kernel':
            self.precision_inv_dis = nn.Parameter(torch.Tensor(1, 1))
            self.precision_inv_dis.data.uniform_(0, 1.0)
            self.weight = nn.Parameter(nn.init.xavier_uniform_(torch.Tensor(self.input_size, self.hidden_size)))
        elif params.metric_type == 'transformer':
            self.linear_sim1 = nn.Linear(self.input_size, self.hidden_size, bias=False)
            self.linear_sim2 = nn.Linear(self.input_size, self.hidden_size, bias=False)
        elif params.metric_type == 'cosine':
            pass
        elif params.metric_type == 'mlp':
            self.lin1 = nn.Linear(self.input_size, self.hidden_size)
            self.lin2 = nn.Linear(self.hidden_size, self.hidden_size)
        elif params.metric_type == 'multi_mlp':
            self.linear_sims1 = nn.ModuleList([nn.Linear(self.input_size, self.hidden_size, bias=False) for _ in range(params.num_pers)])
            self.linear_sims2 = nn.ModuleList([nn.Linear(self.hidden_size, self.hidden_size, bias=False) for _ in range(params.num_pers)])
            print('[ Multi-perspective {} GraphLearner: {} ]'.format(params.metric_type, params.num_pers))
        if self.feature_denoise:
            self.feat_mask = self.construct_feat_mask(self.input_size, init_strategy="constant")
            
    def reset_parameter(self):
        if self.metric_type == 'attention':
            for module in self.linear_sims:
                module.reset_parameters()
        
    def forward(self, node_features, role=None, node2graph=None, mol=None):
        if self.feature_denoise:
            masked_features = self.mask_feature(node_features)
            learned_adj = self.learn_adj(masked_features, role=role, node2graph=node2graph, mol=mol)
            return masked_features, learned_adj
        else:
            learned_adj = self.learn_adj(node_features, role=role, node2graph=node2graph, mol=mol)
            return node_features, learned_adj
    
    def learn_adj(self, context, ctx_mask=None, role=None, node2graph=None, mol=None):
        if self.metric_type == 'attention':
            attention = 0
            for _ in range(len(self.linear_sims)):
                context_fc = torch.relu(self.linear_sims[_](context))
                attention += torch.matmul(context_fc, context_fc.transpose(-1, -2))

            attention /= len(self.linear_sims)
            markoff_value = -INF
        elif self.metric_type == 'weighted_cosine':
            expand_weight_tensor = self.weight_tensor.unsqueeze(1)
            if len(context.shape) == 3:
                expand_weight_tensor = expand_weight_tensor.unsqueeze(1)

            context_fc = context.unsqueeze(0) * expand_weight_tensor
            context_norm = F.normalize(context_fc, p=2, dim=-1)
            attention = torch.matmul(context_norm, context_norm.transpose(-1, -2)).mean(0)
            markoff_value = 0

        elif self.metric_type == 'transformer':
            Q = self.linear_sim1(context)
            attention = torch.matmul(Q, Q.transpose(-1, -2)) / math.sqrt(Q.shape[-1])
            markoff_value = -INF

        elif self.metric_type == 'gat_attention':
            attention = []
            for _ in range(len(self.linear_sims1)):
                a_input1 = self.linear_sims1[_](context)
                a_input2 = self.linear_sims2[_](context)
                attention.append(self.leakyrelu(a_input1 + a_input2.transpose(-1, -2)))

            attention = torch.mean(torch.stack(attention, 0), 0)
            markoff_value = -INF
            # markoff_value = 0

        elif self.metric_type == 'kernel':
            dist_weight = torch.mm(self.weight, self.weight.transpose(-1, -2))
            attention = self.compute_distance_mat(context, dist_weight)
            attention = torch.exp(-0.5 * attention * (self.precision_inv_dis**2))

            markoff_value = 0

        elif self.metric_type == 'cosine':
            context_norm = context.div(torch.norm(context, p=2, dim=-1, keepdim=True))
            attention = torch.mm(context_norm, context_norm.transpose(-1, -2)).detach()
            markoff_value = 0
        elif self.metric_type == 'mlp':
            context_fc = torch.relu(self.lin2(torch.relu(self.lin1(context))))
            attention = torch.matmul(context_fc, context_fc.transpose(-1, -2))
            markoff_value = 0
        elif self.metric_type == 'multi_mlp':
            attention = 0
            for _ in range(self.num_pers):
                context_fc = torch.relu(self.linear_sims2[_](torch.relu(self.linear_sims1[_](context))))
                attention += torch.matmul(context_fc, context_fc.transpose(-1, -2))

            attention /= self.num_pers
           
            markoff_value = -INF
       
        if role is not None:
            role_i = role.view(-1, 1).expand(-1, role.size(0))
            role_j = role.view(1, -1).expand(role.size(0), -1)
            
            mol_i = mol.view(-1, 1).expand(-1, mol.size(0))
            mol_j = mol.view(1, -1).expand(mol.size(0), -1)
            
            role_mask = ((role_i == 0) & (role_j == 0)) | ((role_i == 0) & (role_j == 1))
            inter_mol_mask = (mol_i != mol_j)

            cross_mask = role_mask & inter_mol_mask

            attention = attention.masked_fill(~cross_mask, markoff_value)

        if node2graph is not None:
            node2graph_i = node2graph.view(-1, 1)
            node2graph_j = node2graph.view(1, -1)
            same_graph_mask = (node2graph_i == node2graph_j)
            attention = attention.masked_fill(~same_graph_mask, markoff_value)
       
        if self.graph_type == 'epsilonNN':
            assert self.epsilon is not None
            attention = self.build_epsilon_neighbourhood(attention, self.epsilon, markoff_value)
        elif self.graph_type == 'KNN':
            assert self.top_k is not None
            attention = self.build_knn_neighbourhood(attention, self.top_k, markoff_value)
        elif self.graph_type == 'prob':
            attention = self.build_prob_neighbourhood(attention, temperature=0.05)
        else:
            raise ValueError('Unknown graph_type: {}'.format(self.graph_type))
        if self.graph_type in ['KNN', 'epsilonNN']:
            if self.metric_type in ('kernel', 'weighted_cosine'):
                assert attention.min().item() >= 0
                attention = attention / torch.clamp(torch.sum(attention, dim=-1, keepdim=True), min=VERY_SMALL_NUMBER)
            elif self.metric_type == 'cosine':
                attention = (attention > 0).float()
                attention = normalize_adj(attention)
            elif self.metric_type in ('transformer', 'attention', 'gat_attention'):
                attention = torch.softmax(attention, dim=-1)
       
        prior = torch.full_like(attention, 0.1)

        valid_mask = (attention != markoff_value)
        att_valid = attention[valid_mask]
        prior_valid = prior[valid_mask]
        
        self.kl_loss = self.compute_kl_divergence(att_valid, prior_valid)
        return attention

    def build_knn_neighbourhood(self, attention, top_k, markoff_value):
        top_k = min(top_k, attention.size(-1))
        knn_val, knn_ind = torch.topk(attention, top_k, dim=-1)
        weighted_adjacency_matrix = (markoff_value * torch.ones_like(attention)).scatter_(-1, knn_ind, knn_val)
        weighted_adjacency_matrix = weighted_adjacency_matrix

        return weighted_adjacency_matrix

    def compute_kl_divergence(self, attention, prior_matrix=None):
        attention = torch.clamp(attention, 1e-6, 1. - 1e-6)
        if prior_matrix is None:
           
            prior_matrix = torch.full_like(attention, 0.1)
            diag_indices = torch.arange(attention.shape[-1])
            prior_matrix[..., diag_indices, diag_indices] = 1e-6 
        else:
            prior_matrix = torch.clamp(prior_matrix, 1e-6, 1. - 1e-6)

        kl = attention * (attention / prior_matrix).log() + \
            (1 - attention) * ((1 - attention) / (1 - prior_matrix)).log()

        return kl.mean()

    def build_epsilon_neighbourhood(self, attention, epsilon, markoff_value):
        attention = torch.sigmoid(attention)
        mask = (attention > epsilon).detach().float()
        weighted_adjacency_matrix = attention * mask + markoff_value * (1 - mask)
        return weighted_adjacency_matrix

    def build_prob_neighbourhood(self, attention, temperature=0.1):
        attention = torch.sigmoid(attention)

        weighted_adjacency_matrix = RelaxedBernoulli(temperature=torch.Tensor([temperature]).to(attention.device),
                                                     probs=attention).rsample()
        eps = 0.5
        mask = (weighted_adjacency_matrix > eps).detach().float()
        weighted_adjacency_matrix = weighted_adjacency_matrix * mask + 0.0 * (1 - mask)
        return weighted_adjacency_matrix

    def compute_distance_mat(self, X, weight=None):
        if weight is not None:
            trans_X = torch.mm(X, weight)
        else:
            trans_X = X
        norm = torch.sum(trans_X * X, dim=-1)
        dists = -2 * torch.matmul(trans_X, X.transpose(-1, -2)) + norm.unsqueeze(0) + norm.unsqueeze(1)
        return dists

    def construct_feat_mask(self, feat_dim, init_strategy="normal"):
        mask = nn.Parameter(torch.FloatTensor(feat_dim))
        if init_strategy == "normal":
            std = 0.1
            with torch.no_grad():
                mask.normal_(1.0, std)
        elif init_strategy == "constant":
            with torch.no_grad():
                nn.init.constant_(mask, 0.0)
        return mask

    def mask_feature(self, x, use_sigmoid=True, marginalize=True):
        feat_mask = (torch.sigmoid(self.feat_mask) if use_sigmoid else self.feat_mask)
        if marginalize:
            std_tensor = torch.ones_like(x, dtype=torch.float) / 2
            mean_tensor = torch.zeros_like(x, dtype=torch.float) - x
            z = torch.normal(mean=mean_tensor, std=std_tensor)
            x = x + z * (1 - feat_mask)
        else:
            x = x * feat_mask
        return x

class GCNwithPooling(nn.Module):
    def __init__(self, input_dim, embed_dim, pooling_type='avg'):
        super(GCNwithPooling, self).__init__()
        self.conv1 = GCNConv(input_dim, embed_dim, norm='both', weight=True)
        self.conv2 = GCNConv(embed_dim, embed_dim, norm='both', weight=True)
        self.reset_parameters()
        
        if pooling_type == 'avg':
            self.pool = AvgPooling()
        elif pooling_type == 'weighted':
            self.pool = WeightAndSum(embed_dim)
        elif pooling_type == 'attention':
            gate_nn = nn.Linear(embed_dim, 1)
            self.pool = GlobalAttentionPooling(gate_nn)
        elif pooling_type == 'set2set':
            self.pool = Set2Set(embed_dim, n_iters=2, n_layers=1)
        else:
            raise ValueError(f"Unknown pooling type: {pooling_type}")

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        
    def forward(self, g, h):
        x = F.relu(self.conv1(g, h, edge_weight=g.edata['e_w']))
        skip_conn1 = self.pool(g, x)
        x = F.relu(self.conv2(g, x, edge_weight=g.edata['e_w']))
        x_node = x  
       
        x = self.pool(g, x)

        output = skip_conn1 + x

        return output,x_node

class ResidualEasyMLPReactionConditionDecoder(nn.Module):
    def __init__(self, input_dim, output_dims, dropout_rate=0.2):
        super(ResidualEasyMLPReactionConditionDecoder, self).__init__()

        self.output_dims = output_dims
        self.dropout_rate = dropout_rate

        self.not_softmax_out = self.training

        self.h_dim = 4096
        out_size = 256
        hidden_size = 512
       
        self.project_r = nn.Sequential(
            nn.Linear(input_dim*3, 4096),
            nn.PReLU()
        )
       
        self.embed_c1 = nn.Linear(output_dims['catalyst1'], out_size)
        self.embed_s1 = nn.Linear(output_dims['solvent1'], out_size)
        self.embed_s2 = nn.Linear(output_dims['solvent2'], out_size)
        self.embed_r1 = nn.Linear(output_dims['reagent1'], out_size)
        
        self.c1_func = nn.Sequential(
            nn.Linear(self.h_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['catalyst1'])
        )

        self.s1_func = nn.Sequential(
            nn.Linear(self.h_dim + out_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['solvent1'])
        )

        self.s2_func = nn.Sequential(
            nn.Linear(self.h_dim + out_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['solvent2'])
        )

        self.r1_func = nn.Sequential(
            nn.Linear(self.h_dim + out_size * 3, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['reagent1'])
        )

        self.r2_func = nn.Sequential(
            nn.Linear(self.h_dim + out_size * 4, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['reagent2'])
        )
        
        self.s1_aux_func = nn.Sequential(
            nn.Linear(self.h_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, self.output_dims['solvent1'])
        )
        
        self.s2_aux_func = nn.Sequential(
            nn.Linear(self.h_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, self.output_dims['solvent2'])
        )
        
        self.r1_aux_func = nn.Sequential(
            nn.Linear(self.h_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, self.output_dims['reagent1'])
        )
        
        self.r2_aux_func = nn.Sequential(
            nn.Linear(self.h_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, self.output_dims['reagent2'])
        )
        self.act = nn.PReLU()
      
    def fp_func(self, fp_emb, old_emb=None):
        if old_emb is not None:
            fp_emb = torch.cat([fp_emb, old_emb], dim=1)
       
        x = self.project_r(fp_emb)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        return x

    def get_one_hot_input(self, label, dim):
        onehot = F.one_hot(label.long(), num_classes=dim)
        return onehot.float()

    def forward(self, reaction_graph_embed, pfp=None, c1=None, s1=None, s2=None, r1=None, r2=None):
        
        x = self.fp_func(reaction_graph_embed, old_emb=pfp)
        
        c1_logits = self.c1_func(x)
        c1_input = self.get_one_hot_input(c1, self.output_dims['catalyst1'])
        c1_embed = F.relu(self.embed_c1(c1_input))
       
        s1_logits, s1_embed = None, None
        if s1 is not None:
            s1_input = self.get_one_hot_input(s1, self.output_dims['solvent1'])
            s1_embed = F.relu(self.embed_s1(s1_input))
            s1_input_combined = torch.cat([x, c1_embed], dim=1)
            s1_logits = self.s1_func(s1_input_combined) + self.s1_aux_func(x)
            
        s2_logits, s2_embed = None, None
        if s2 is not None and s1_embed is not None:
            s2_input = self.get_one_hot_input(s2, self.output_dims['solvent2'])
            s2_embed = F.relu(self.embed_s2(s2_input))
            
            s2_input_combined = torch.cat([x, c1_embed, s1_embed], dim=1)
            
            s2_logits = self.s2_func(s2_input_combined) + self.s2_aux_func(x)
            
        r1_logits, r1_embed = None, None
        if r1 is not None and s2_embed is not None:
            r1_input = self.get_one_hot_input(r1, self.output_dims['reagent1'])
            r1_embed = F.relu(self.embed_r1(r1_input))
            
            r1_input_combined = torch.cat([x, c1_embed, s1_embed, s2_embed], dim=1)
           
            r1_logits = self.r1_func(r1_input_combined) + self.r1_aux_func(x)
           
        r2_logits = None
        if r2 is not None and r1_embed is not None:
            
            r2_input_combined = torch.cat([x, c1_embed, s1_embed, s2_embed, r1_embed], dim=1)
           
            r2_logits = self.r2_func(r2_input_combined) + self.r2_aux_func(x)
           
        if not self.not_softmax_out:
            c1_logits = F.softmax(c1_logits, dim=1)
            s1_logits = F.softmax(s1_logits, dim=1)
            s2_logits = F.softmax(s2_logits, dim=1)
            r1_logits = F.softmax(r1_logits, dim=1)
            r2_logits = F.softmax(r2_logits, dim=1)

        return c1_logits, s1_logits, s2_logits, r1_logits, r2_logits

class ReactionConditionPredictor(nn.Module):
   
    def __init__(self, args, in_dim, hidden_dim, out_dim, num_heads, num_layers, num_relations, d_model, num_decoder_layers, tgt_vocab_size, dim_feedforward, condition_label_mapping, num_node_types, dropout=0.1):
        super(ReactionConditionPredictor, self).__init__()
        
        self.edge_mlp = nn.Sequential(
            nn.Linear(args.embed_dim * 2, args.embed_dim),
            nn.ReLU(),
            nn.Linear(args.embed_dim, 1)
        )
        
        self.node_mlp = nn.Sequential(
            nn.Linear(args.embed_dim, args.embed_dim),
            nn.ReLU(),
            nn.Linear(args.embed_dim, 1)
        )
        
        self.mpn = MPNN(
            node_in_feats=105,
            edge_in_feats=10,
            hidden_feats=300,
            num_step_message_passing=2,
        )
        
        self.graph_learner = GraphLearner(args)
        self.gnn = GCNwithPooling(args.input_size, args.embed_dim, pooling_type='attention')
        
        self.condition_label_mapping = condition_label_mapping
        self.condition2label = {
            "catalyst1": len(self.condition_label_mapping[0]),
            "solvent1": len(self.condition_label_mapping[1]),
            "solvent2": len(self.condition_label_mapping[2]),
            "reagent1": len(self.condition_label_mapping[3]),
            "reagent2": len(self.condition_label_mapping[4]),
        }
        
        decoder_type = 'ResidualeasyMLP'
        
        if decoder_type == 'MLP':
            self.decoder = MLPReactionConditionDecoder(
                input_dim=d_model, 
                output_dims=self.condition2label
            )
        elif decoder_type == 'EasyMLP':
            self.decoder = EasyMLPReactionConditionDecoder(
                input_dim=d_model, 
                output_dims=self.condition2label
            )
        elif decoder_type == 'ResidualeasyMLP':
            self.decoder = ResidualEasyMLPReactionConditionDecoder(
                input_dim=d_model, 
                output_dims=self.condition2label
            )
        elif decoder_type == 'PretrainedMLP':
            self.decoder = PretrainEasyMLPReactionConditionDecoder(
                input_dim=d_model, 
                output_dims=self.condition2label,
                mapping=self.condition_label_mapping
            )
        elif decoder_type == 'Transformer':
            self.decoder = ReactionConditionDecoder(
                d_model=d_model,
                num_heads=num_heads,
                num_layers=num_decoder_layers,
                tgt_vocab_size=tgt_vocab_size,
                dim_feedforward=dim_feedforward,
                dropout=dropout
            )
        else:
            from ipdb import set_trace;set_trace()

        self.old_g_projector = nn.Linear(1024, 256)
        
        layernorm_flag = False
        self.layernorm_flag = layernorm_flag
        if layernorm_flag:
            self.layer_norm = nn.LayerNorm(300)   

        proj_dim = args.embed_dim
        self.proj = nn.Sequential(
            nn.Linear(args.embed_dim, args.embed_dim),
            nn.BatchNorm1d(args.embed_dim),
            nn.ReLU(),
            nn.Linear(args.embed_dim, proj_dim)
        )
        
        self.loss_fn = nn.CrossEntropyLoss()
        
    def get_mean_graph_feature(self,product_graph, role_type=1):
        mol_feats_list = []
        if product_graph is not None:
            product_graph_list = dgl.unbatch(product_graph)
        for i, product_g in enumerate(product_graph_list):
            mol_ids = product_g.ndata['mol_id']
            roles = product_g.ndata['role']
            mol_feats = product_g.ndata['mol_feat']
            
            selected_mol_ids = torch.unique(mol_ids[roles == role_type])
            selected_feats = []
            
            for mol_id in selected_mol_ids:
                atom_mask = (mol_ids == mol_id)
                feat = mol_feats[atom_mask].mean(dim=0) 
                selected_feats.append(feat)
                
            
            if selected_feats:
                graph_feat = torch.stack(selected_feats).sum(dim=0)
            else:
                graph_feat = torch.zeros_like(mol_feats[0])  

            mol_feats_list.append(graph_feat)
            
        return torch.stack(mol_feats_list).to(product_graph.device)
    
    def batch_graph_learner(self, batch_g, layernorm_flag=False, mol_feat_flag=False,
                        new_batch_feature=None, node2graph=None, new_graph_feature=None):
       
        device = batch_g.device
        num_nodes = batch_g.num_nodes()

       
        node_features = new_batch_feature if new_batch_feature is not None else batch_g.ndata['features']
        node_roles = batch_g.ndata['role'] if 'role' in batch_g.ndata else None
        mol_ids = batch_g.ndata['mol_id'] if 'mol_id' in batch_g.ndata else None

       
        if node2graph is None:
            node2graph = self.get_node_to_graph_map(batch_g).to(device)

        node_features, learned_adj = self.graph_learner(
            node_features, role=node_roles, node2graph=node2graph,mol=mol_ids
        )  

      
        old_adj = torch.zeros((num_nodes, num_nodes), device=device)
        src_old, dst_old = batch_g.edges()
        old_adj[src_old, dst_old] = 1.0 


        fused_adj = torch.clamp(old_adj + learned_adj, 0.0, 1.0)


        fused_src, fused_dst = torch.nonzero(fused_adj > 0, as_tuple=True)
        fused_g = dgl.graph((fused_src, fused_dst), num_nodes=num_nodes, device=device)
        fused_g.edata['e_w'] = fused_adj[fused_src, fused_dst]


        
        fused_g.ndata['features'] = node_features

        fused_g.ndata['mol_id'] = mol_ids
        fused_g.ndata['role'] = node_roles

        fused_g = dgl.remove_self_loop(fused_g)
        fused_g = dgl.add_self_loop(fused_g)
        
        subgraph_node_ids = [torch.where(node2graph == i)[0] for i in range(batch_g.batch_size)]

        fused_graphs = [dgl.node_subgraph(fused_g, ids) for ids in subgraph_node_ids]
        batched_fused = dgl.batch(fused_graphs)
        
      
        batched_old = batch_g
        return batched_fused, batched_old, (None, None)
        
    def get_node_to_graph_map(self, batched_graph):
       
        num_nodes_per_graph = batched_graph.batch_num_nodes()
        batch_id_list = []
        for i, n in enumerate(num_nodes_per_graph):
            batch_id_list.append(torch.full((n,), i, dtype=torch.long))
        batch_tensor = torch.cat(batch_id_list, dim=0)
        return batch_tensor 
    
    def get_graph2rxn_and_graph_role(self,node_batch, node_role, mol_id, max_mols_per_rxn=1000):
       
        mol_key = node_batch * max_mols_per_rxn + mol_id 

       
        unique_keys, inverse_idx = torch.unique(mol_key, return_inverse=True)


        _, unique_indices = scatter_min(
            torch.arange(len(mol_key), device=mol_key.device),
            inverse_idx,
            dim=0
        )

      
        graph2rxn = node_batch[unique_indices]     
        graph_role = node_role[unique_indices]    

        return graph2rxn, graph_role
    
    def forward(self, g, node_features, tgt, node_types=None, edge_types=None, tgt_mask=None,tgt_key_padding_mask=None, memory_key_padding_mask=None, pfp=None, rfp=None, product_graph=None):
        
        if product_graph is not None:
            new_node_feature, new_graph_feature = self.mpn(product_graph)
           
            device = new_node_feature.device  
            node_batch = self.get_node_to_graph_map(g)
            node_batch = node_batch.to(device)
            
            node_role = product_graph.ndata['role']
            node_role = node_role.to(device)
            
            node_molid = product_graph.ndata['mol_id']
            node_molid = node_molid.to(device)
            
            new_g, old_g, _ = self.batch_graph_learner(g, new_batch_feature=new_node_feature, node2graph=node_batch, new_graph_feature=None)
            
            graph2rxn, graph_role = self.get_graph2rxn_and_graph_role(
                node_batch=node_batch,
                node_role=node_role,
                mol_id=node_molid
            )
            
            graph2rxn = graph2rxn.to(device)
            graph_role = graph_role.to(device)
            
            reactant_repr = scatter_add(new_graph_feature[graph_role == 0], graph2rxn[graph_role == 0], dim=0)
            product_repr  = scatter_add(new_graph_feature[graph_role == 1], graph2rxn[graph_role == 1], dim=0)
            
        else:
            new_g, old_g, old_g_out = self.batch_graph_learner(g)
        
      
        g_out, node_repr = self.gnn(new_g, new_g.ndata['features'])
        
       
        edge_label = g.edata['reaction_center'].float()
        src, dst = g.edges()
        edge_repr = torch.cat([
            node_repr[src],
            node_repr[dst]
        ], dim=1)
        
        node_label = g.ndata['reaction_center'].float()
        
        node_logits = self.node_mlp(node_repr).squeeze(-1)
        edge_logits = self.edge_mlp(edge_repr).squeeze(-1) 
        
        node_loss = F.binary_cross_entropy_with_logits(node_logits, node_label)
        edge_loss = F.binary_cross_entropy_with_logits(edge_logits, edge_label)
        aux_loss = node_loss + edge_loss
       
        
        kl_loss = None
        if self.graph_learner.kl_loss is not None:
           
            kl_loss = self.graph_learner.kl_loss
        
       
        learned_g_out = self.proj(g_out)
        
       
        g_out = self.old_g_projector(reactant_repr)
        
        old_g_out = self.old_g_projector(product_repr)
        
        g_out = old_g_out - g_out
        
        
        old_g_out = torch.cat([old_g_out, learned_g_out], dim=1)
        
        c1, s1, s2, r1, r2 = tgt[:, 0], tgt[:, 1], tgt[:, 2], tgt[:, 3], tgt[:, 4]

       
        c1_pred,s1_pred,s2_pred,r1_pred,r2_pred  = self.decoder(g_out, pfp=old_g_out, c1=c1, s1=s1, s2=s2, r1=r1, r2=r2)
      
        logits = {
            'catalyst1': c1_pred,
            'solvent1': s1_pred,
            'solvent2': s2_pred,
            'reagent1': r1_pred,
            'reagent2': r2_pred
        }
      
        return logits, aux_loss, kl_loss
    
    def caculate_weighted_loss(self, loss, weights=1):
        loss = loss * weights
        return loss
    
    def compute_loss(self, logits, labels, loss_weight=[1, 1, 1, 1, 1],return_detail=False):
        batch_loss_list = []
        loss = 0.0
        
        c1_pred = logits['catalyst1']
        s1_pred = logits['solvent1']
        s2_pred = logits['solvent2']
        r1_pred = logits['reagent1']
        r2_pred = logits['reagent2']
        
        c1, s1, s2, r1, r2 = labels[:, 0], labels[:, 1], labels[:, 2], labels[:, 3], labels[:, 4]

        loss_c1 = self.loss_fn(c1_pred, c1)
        batch_loss_list += [loss_c1]
        
        loss_s1 = self.loss_fn(s1_pred, s1)
        batch_loss_list += [loss_s1]
        
        loss_s2 = self.loss_fn(s2_pred, s2)
        batch_loss_list += [loss_s2]
        
        loss_r1 = self.loss_fn(r1_pred, r1)
        batch_loss_list += [loss_r1]
        
        loss_r2 = self.loss_fn(r2_pred, r2)
        batch_loss_list += [loss_r2]
        
        loss_dict = {
            'loss_catalyst1': loss_c1,
            'loss_solvent1': loss_s1,
            'loss_solvent2': loss_s2,
            'loss_reagent1': loss_r1,
            'loss_reagent2': loss_r2,
        }
        
        for _loss, w in zip(batch_loss_list, loss_weight):
            loss += self.caculate_weighted_loss(_loss, w)
        
        if return_detail:
            return loss, loss_dict
        else:
            return loss
    
    def translate(self, g, node_features, node_types, edge_types, max_len, beam=None, pfp=None, rfp=None, product_graph=None):
        
        if beam is None:
            beam = {'c1': 1, 's1': 3, 's2': 1, 'r1': 5, 'r2': 1}
            
        if product_graph is not None:
            new_node_feature, new_graph_feature = self.mpn(product_graph)
           
            device = new_node_feature.device 
            node_batch = self.get_node_to_graph_map(g)
            node_batch = node_batch.to(device)
            
            node_role = product_graph.ndata['role']
            node_role = node_role.to(device)
            
            node_molid = product_graph.ndata['mol_id']
            node_molid = node_molid.to(device)
            
            new_g, old_g, _ = self.batch_graph_learner(g, new_batch_feature=new_node_feature, node2graph=node_batch, new_graph_feature=None)
            
            graph2rxn, graph_role = self.get_graph2rxn_and_graph_role(
                node_batch=node_batch,
                node_role=node_role,
                mol_id=node_molid
            )
            
            graph2rxn = graph2rxn.to(device)
            graph_role = graph_role.to(device)
            
            reactant_repr = scatter_add(new_graph_feature[graph_role == 0], graph2rxn[graph_role == 0], dim=0)
            product_repr  = scatter_add(new_graph_feature[graph_role == 1], graph2rxn[graph_role == 1], dim=0)
            
        else:
            new_g, old_g, old_g_out = self.batch_graph_learner(g)
        
        g_out, _ = self.gnn(new_g, new_g.ndata['features'])
        learned_g_out = self.proj(g_out)
        
        g_out = self.old_g_projector(reactant_repr)
        
        old_g_out = self.old_g_projector(product_repr)
        
        g_out = old_g_out - g_out
        
        old_g_out = torch.cat([old_g_out, learned_g_out], dim=1)
        
        
        one_batch_preds = []
        one_batch_scores = []
       
        fp_embed = self.decoder.fp_func(g_out, old_emb=old_g_out)
       
        c1_preds = self.decoder.c1_func(fp_embed)
       
        c1_preds = F.softmax(c1_preds, dim=1)
        
       
        c1_scores, c1_cdts = c1_preds.squeeze().topk(beam['c1'])
        
        for c1_top in range(c1_cdts.size(-1)):
            
            c1_pred = c1_cdts[:, c1_top]
            c1_score = c1_scores[:, c1_top]

            c1_input = self.decoder.get_one_hot_input(
                c1_pred, self.condition2label['catalyst1'])
            
            c1_input = F.relu(self.decoder.embed_c1(c1_input))
            
            s1_preds = self.decoder.s1_func(torch.cat([fp_embed, c1_input], dim=1))
            s1_preds += self.decoder.s1_aux_func(fp_embed)
            
            s1_preds = F.softmax(s1_preds, dim=1)
                
            s1_scores, s1_cdts = s1_preds.squeeze().topk(beam['s1'])
            for s1_top in range(s1_cdts.size(-1)):
                s1_pred = s1_cdts[:, s1_top]
                s1_score = s1_scores[:, s1_top]
                s1_input = self.decoder.get_one_hot_input(
                    s1_pred, self.condition2label['solvent1'])
                
                s1_input = F.relu(self.decoder.embed_s1(s1_input))
                s2_preds = self.decoder.s2_func(torch.cat([fp_embed, c1_input, s1_input], dim=1))
                s2_preds += self.decoder.s2_aux_func(fp_embed)
                
                s2_preds = F.softmax(s2_preds, dim=1)
                
                s2_scores, s2_cdts = s2_preds.squeeze().topk(
                    beam['s2'])
                for s2_top in range(s2_cdts.size(-1)):
                    s2_pred = s2_cdts[:, s2_top]
                    s2_score = s2_scores[:, s2_top]
                    s2_input = self.decoder.get_one_hot_input(
                        s2_pred, self.condition2label['solvent2'])

                    s2_input = F.relu(self.decoder.embed_s2(s2_input))
                    r1_preds = self.decoder.r1_func(torch.cat([fp_embed, c1_input, s1_input, s2_input], dim=1))
                    r1_preds += self.decoder.r1_aux_func(fp_embed)
                    
                    r1_preds = F.softmax(r1_preds, dim=1)
                
                    r1_scores, r1_cdts = r1_preds.squeeze().topk(
                        beam['r1'])
                    for r1_top in range(r1_cdts.size(-1)):
                        
                        r1_pred = r1_cdts[:, r1_top]
                        r1_score = r1_scores[:, r1_top]
                        r1_input = self.decoder.get_one_hot_input(
                            r1_pred, self.condition2label['reagent1'])

                        r1_input = F.relu(self.decoder.embed_r1(r1_input))
                        r2_preds = self.decoder.r2_func(torch.cat([fp_embed, c1_input, s1_input, s2_input, r1_input], dim=1))
                        r2_preds += self.decoder.r2_aux_func(fp_embed)
                        r2_preds = F.softmax(r2_preds, dim=1)
                        
                        r2_scores, r2_cdts = r2_preds.squeeze().topk(
                            beam['r2'])
                        for r2_top in range(r2_cdts.size(-1)):
                            
                            r2_pred = r2_cdts[:, r2_top]
                            r2_score = r2_scores[:, r2_top]
                            
                            one_pred = torch.cat([c1_pred.unsqueeze(1), s1_pred.unsqueeze(
                                1), s2_pred.unsqueeze(1), r1_pred.unsqueeze(1), r2_pred.unsqueeze(1)], dim=-1)
                            one_score = c1_score * s1_score * s2_score * r1_score * r2_score
                            one_batch_preds.append(one_pred)
                            one_batch_scores.append(one_score)

        one_batch_preds = torch.stack(one_batch_preds, dim=0) 
        one_batch_scores = torch.stack(one_batch_scores, dim=0) 
        
        sorted_one_batch_preds = []
        sorted_one_batch_scores = []
        batch_size = g_out.size(0) 

        for n in range(batch_size):
            sorted_indices = one_batch_scores[:, n].argsort(descending=True) 
            sorted_one_batch_preds.append(one_batch_preds[sorted_indices, n, :])  
            sorted_one_batch_scores.append(one_batch_scores[sorted_indices, n]) 

        sorted_one_batch_preds = torch.cat(
                [x.unsqueeze(0) for x in sorted_one_batch_preds], dim=0)
        sorted_one_batch_scores = torch.cat(
                [x.unsqueeze(0) for x in sorted_one_batch_scores], dim=0)
        
        return sorted_one_batch_preds, sorted_one_batch_scores