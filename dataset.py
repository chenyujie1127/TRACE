from dgllife.model.gnn.gin import GIN
from dgllife.utils import PretrainAtomFeaturizer, PretrainBondFeaturizer, mol_to_bigraph
from dgl.nn.pytorch.glob import AvgPooling, SumPooling
import dgl
import json
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from rdkit import Chem
from tqdm import tqdm
from rdkit.Chem import AllChem,DataStructs
from torch.nn import LayerNorm
import os
import pickle
import logging
from collections import defaultdict
from rdkit.Chem.Scaffolds import MurckoScaffold
import rdkit.Chem.rdchem as rdchem

GLOBAL_N_MAP = {'MoleculeNode': 0, 'ReactantsNode': 1, 'ProductsNode': 2, 'AtomNode': 3, 'MotifNode': 4}
GLOBAL_REL_MAP = {'MoleculeNode::belongs_to::ReactantsNode': 0, 'MoleculeNode::belongs_to::ProductsNode': 1, 'AtomNode::bond_connect_SINGLE::AtomNode': 2, 'AtomNode::bond_connect_DOUBLE::AtomNode': 3, 'AtomNode::bond_connect_AROMATIC::AtomNode': 4, 'MotifNode::part_of::MoleculeNode': 5, 'AtomNode::in_motif::MotifNode': 6, 'MotifNode::Intra_connected::MotifNode': 7, 'MotifNode::Inter_connected::MotifNode': 8, 'MoleculeNode::coexist::MoleculeNode': 9, 'AtomNode::bond_connect_TRIPLE::AtomNode': 10}
GLOBAL_LOCK = False 

import json

bt_to_electron = {
    Chem.rdchem.BondType.SINGLE: 2,
    Chem.rdchem.BondType.DOUBLE: 4,
    Chem.rdchem.BondType.TRIPLE: 6,
    Chem.rdchem.BondType.AROMATIC: 3
}

d_model = 300
layer_norm = LayerNorm(d_model)

from rdkit import Chem

def smiles_to_mol_set(smiles: str) -> set:
    mols = []
    for s in smiles.split("."):
        mol = Chem.MolFromSmiles(s)
        if mol:
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            smiles_canon = Chem.MolToSmiles(mol, canonical=True)
            mols.append(smiles_canon)
    return set(mols)

def check_rxn_structure_equal(rxn_smi_mapped: str, canonical_rxn: str) -> bool:
    try:
        r1, p1 = rxn_smi_mapped.split(">>")
        r2, p2 = canonical_rxn.split(">>")
        return smiles_to_mol_set(r1) == smiles_to_mol_set(r2) and smiles_to_mol_set(p1) == smiles_to_mol_set(p2)
    except Exception as e:
        print("Error: ", e)
        return False

def save_unique_conditions(database, output_json_path):
    condition_cols = ['catalyst1', 'solvent1', 'solvent2', 'reagent1', 'reagent2']
    condition_dict = {}

    for col in condition_cols:
        unique_values = database[col].dropna().unique().tolist()
        condition_dict[col] = [""] + unique_values
    
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(condition_dict, f, ensure_ascii=False, indent=4)
        
    print(f"Save to: {output_json_path}")

def load_dataset(dataset_root, database_fname, use_temperature=False):
    import json
    reaction_file = os.path.abspath(os.path.join(dataset_root, "USPTO_condition_weaksupervised.jsonl"))
    with open(reaction_file, 'r', encoding='utf-8') as f:
        reaction_info_list = [json.loads(line) for line in f]
    reaction_info_df = pd.DataFrame(reaction_info_list)
    reaction_info_df = reaction_info_df.drop_duplicates(subset='canonical_rxn', keep='first')
    assert 'canonical_rxn' in reaction_info_df.columns
    
    csv_fpath = os.path.abspath(os.path.join(dataset_root, database_fname))
    logging.info('Reading database csv from {}...'.format(csv_fpath))
    database = pd.read_csv(csv_fpath)
    
    database = database.merge(
        reaction_info_df, 
        on='canonical_rxn', 
        how='left', 
        suffixes=('', '_reaction_info')
    )
    
    file_path = os.path.abspath(os.path.join(dataset_root, "condition_split_5_dict_final.json"))
    
    if not os.path.exists(file_path):
        save_unique_conditions(database, file_path)
   
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)  
    
    catalyst1 = data['catalyst1']
    solvent1 = data['solvent1']
    solvent2 = data['solvent2']
    reagent1 = data['reagent1']
    reagent2 = data['reagent2']
    
    catalyst1_to_id = {name: idx for idx, name in enumerate(catalyst1)}
    solvent1_to_id = {name: idx for idx, name in enumerate(solvent1)}
    solvent2_to_id = {name: idx for idx, name in enumerate(solvent2)}
    reagent1_to_id = {name: idx for idx, name in enumerate(reagent1)}
    reagent2_to_id = {name: idx for idx, name in enumerate(reagent2)}
    
    id_to_catalyst1 = {idx: name for name, idx in catalyst1_to_id.items()}
    id_to_solvent1 = {idx: name for name, idx in solvent1_to_id.items()}
    id_to_solvent2 = {idx: name for name, idx in solvent2_to_id.items()}
    id_to_reagent1 = {idx: name for name, idx in reagent1_to_id.items()}
    id_to_reagent2 = {idx: name for name, idx in reagent2_to_id.items()}
    
    mapping_dict = {
        'catalyst1': catalyst1_to_id,
        'solvent1': solvent1_to_id,
        'solvent2': solvent2_to_id,
        'reagent1': reagent1_to_id,
        'reagent2': reagent2_to_id
    }
   
    all_condition_labels_fpath = os.path.join(
        dataset_root, '{}_condition_labels_rcr_5.pkl'.format(database_fname.split('.')[0]))
    if not os.path.exists(all_condition_labels_fpath):
        
        condition_cols = ['catalyst1', 'solvent1',
                          'solvent2', 'reagent1', 'reagent2']
        all_condition_labels = []
       
        for _, row in tqdm(database[condition_cols].fillna('').iterrows(), total=len(database)):
            row_ids = [mapping_dict[col].get(row[col], 0) for col in condition_cols]
            all_condition_labels.append(row_ids)
            
        assert(len(database) == len(all_condition_labels))
            
        with open(all_condition_labels_fpath, 'wb') as f:
            pickle.dump(all_condition_labels, f)
        
    else:
        print('Loading cache..')
        with open(all_condition_labels_fpath, 'rb') as f:
            all_condition_labels = pickle.load(f)
    
    assert len(database) == len(all_condition_labels)
    database['condition_labels'] = all_condition_labels
    condition_label_mapping = (id_to_catalyst1, id_to_solvent1, id_to_solvent2, id_to_reagent1, id_to_reagent2)
    
    return database, condition_label_mapping

def canonicalize_smiles(smiles_list):
    return tuple(Chem.MolToSmiles(Chem.MolFromSmiles(smi), canonical=True) if Chem.MolFromSmiles(smi) else smi for smi in smiles_list)

def normalize_feature(x):
    return (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + 1e-6)

class ReactionGraphDataset(Dataset):

    def __init__(self, database_df, cache_path=None, num_feature=256, n_map=None, rel_map=None, update_global=True, ib_graph=None, dgl_graph=None, mode='train', device='cuda'):
        
        global GLOBAL_N_MAP, GLOBAL_REL_MAP, GLOBAL_LOCK
        self.device = device
        self.num_feature = num_feature
        self.n_map = n_map if n_map is not None else GLOBAL_N_MAP
        self.rel_map = rel_map if rel_map is not None else GLOBAL_REL_MAP
        self.update_global = update_global and not GLOBAL_LOCK
        
        self.data = database_df.loc[database_df['dataset'] == mode]
       
        is_train = "train" in mode
        
        self.data[['reactant_smiles', 'product_smiles']] = self.data['canonical_rxn'].apply(
            lambda x: pd.Series(self.parse_smiles_column(x))
        )
        
        graph_cache_path = cache_path.replace('.pkl', '_graph.bin') if cache_path else None
        meta_cache_path = cache_path.replace('.pkl', '_meta.pkl') if cache_path else None
        
        dir_path = os.path.dirname(meta_cache_path) 
        new_file_name = mode + '_rxn_cache_meta.pkl'
        meta_cache_path = os.path.join(dir_path, new_file_name)
        
        self.pfp = []
        self.rfp = []
    
        if cache_path and os.path.exists(graph_cache_path) and os.path.exists(meta_cache_path):
            print(f"[CACHE] from:{graph_cache_path}")
            self.ib_reaction_graphs, label_dict = dgl.load_graphs(graph_cache_path)

            self.labels = list(label_dict['labels'])
            
            return
        
        
        self.labels = []
        self.ib_reaction_graphs = []
        self.idx = []
        
        for idx, (_, row) in enumerate(tqdm(self.data.iterrows(), total=len(self.data), desc="Processing Data")):
            
            reactant_smiles = row["reactant_smiles"]
            product_smiles = row["product_smiles"]
           
            labels = row["condition_labels"]
            
            reaction_info = {
                "core": row['core'],
                "rxn_smi": row['rxn_smi'],
                "core_edits":row['core_edits'],
                "lg_edits":row['lg_edits'],
            }
            
            if ib_graph:
                ib_reaction_graph = self.construct_reaction_graph_with_orifeature(reactant_smiles, product_smiles,reactioninfo=reaction_info)
                if ib_reaction_graph is None:
                    print("ib_reaction_graph None")
                    continue
                self.ib_reaction_graphs.append(ib_reaction_graph)
            fp = False
            if fp:
                pfp, rfp = self.create_rxn_Morgan2FP_separately('.'.join(reactant_smiles),'.'.join(product_smiles))
                self.pfp.append(torch.tensor(pfp, dtype=torch.float32))
                self.rfp.append(torch.tensor(rfp, dtype=torch.float32))
            self.labels.append(torch.tensor(labels, dtype=torch.float32))
            self.idx.append(torch.tensor(idx, dtype=torch.float32))

        if cache_path:
            
            print(f"[CACHE] to: {graph_cache_path}")
            dgl.save_graphs(graph_cache_path, self.ib_reaction_graphs, {
                'labels': torch.stack(self.labels)
            })

        GLOBAL_LOCK = True
    
    def parse_smiles_column(self,text):
        
        reactants, products = text.split(">>")  
        return reactants.split("."), products.split(".")

    def get_ring_size_type(self, atom, ring_sizes):

        ring_size_one_hot = [1 if atom.IsInRingSize(size) else 0 for size in ring_sizes]

        return ring_size_one_hot
        
    def one_of_k_encoding(self, x, allowable_set):
        if x not in allowable_set:
            raise Exception(f"input {x} not in allowable set {allowable_set}")
        return [x == s for s in allowable_set]

    def one_of_k_encoding_unk(self, x, allowable_set):
        if x not in allowable_set:
            x = allowable_set[-1]
        return [x == s for s in allowable_set]

    def atom_features(self,atom, use_chirality=True, explicit_H=True):
        results = self.one_of_k_encoding_unk(
            atom.GetSymbol(),
            ['Ag', 'Al', 'As', 'Au', 'B', 'Ba', 'Bi', 'Br', 'C', 'Ca', 'Cd', 'Ce', 'Cl', 'Co', 'Cr', 'Cu', 'F', 'Fe', 'Ga', 'Gd', 'Ge', 'H', 'Hf', 'Hg', 'I', 'K', 'La', 'Li', 'Mg', 'Mn', 'Mo', 'N', 'Na', 'Ni', 'O', 'Os', 'P', 'Pb', 'Pd', 'Pt', 'Rb', 'Rh', 'Ru', 'S', 'Sb', 'Se', 'Si', 'Sm', 'Sn', 'Tb', 'Te', 'Ti', 'Tl', 'U', 'V', 'W', 'Xe', 'Y', 'Zn', 'Zr','Other']) + \
            self.one_of_k_encoding_unk(atom.GetDegree(), list(range(0, 11))) + \
            self.one_of_k_encoding_unk(atom.GetFormalCharge(),[-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7,'Other']) + \
            self.one_of_k_encoding_unk(atom.GetNumRadicalElectrons(),[0, 1, 2, 'Other']) + \
            self.one_of_k_encoding_unk(atom.GetHybridization(), [
                Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
                Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
                Chem.rdchem.HybridizationType.SP3D2, 'Other']) + \
            [atom.GetIsAromatic()] + \
            self.get_ring_size_type(atom, [3, 4, 5, 6, 7, 8])

        if not explicit_H:
            results += self.one_of_k_encoding_unk(atom.GetTotalNumHs(), list(range(0, 5)))

        if use_chirality:
            try:
                results += self.one_of_k_encoding_unk(atom.GetProp('_CIPCode'), ['R', 'S'])
            except:
                results += [False, False]
            results += [atom.HasProp('_ChiralityPossible')]
        return np.array(results, dtype=np.float32)

    def bond_features(self, bond, use_chirality=True):
        bt = bond.GetBondType()
        bond_feats = [
            bt == Chem.rdchem.BondType.SINGLE,
            bt == Chem.rdchem.BondType.DOUBLE,
            bt == Chem.rdchem.BondType.TRIPLE,
            bt == Chem.rdchem.BondType.AROMATIC,
            bond.GetIsConjugated(),
            bond.IsInRing()
        ]
        if use_chirality:
            bond_feats += self.one_of_k_encoding_unk(
                str(bond.GetStereo()),
                ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE"]
            )
        return np.array(bond_feats, dtype=np.float32)
    
    def get_atom_features(self, atom):
        return self.atom_features(atom)

    def get_bond_features(self, bond):
        return self.bond_features(bond)

    def one_hot_encoding(self, value, options):
        encoding = [0] * len(options)
        if value in options:
            encoding[options.index(value)] = 1
        return encoding
    
    def create_rxn_Morgan2FP_separately(self, rsmi, psmi, rxnfpsize=16384, pfpsize=16384, useFeatures=False, calculate_rfp=True, useChirality=True):
        rsmi = rsmi.encode('utf-8')
        psmi = psmi.encode('utf-8')
        try:
            mol = Chem.MolFromSmiles(rsmi)
        except Exception as e:
            print(e)
            return
        try:
            fp_bit = AllChem.GetMorganFingerprintAsBitVect(
                mol=mol, radius=2, nBits=rxnfpsize, useFeatures=useFeatures, useChirality=useChirality)
            fp = np.empty(rxnfpsize, dtype='float32')
            DataStructs.ConvertToNumpyArray(fp_bit, fp)
        except Exception as e:
            print("Cannot build reactant fp due to {}".format(e))
            return
        rfp = fp

        try:
            mol = Chem.MolFromSmiles(psmi)
        except Exception as e:
            return
        try:
            fp_bit = AllChem.GetMorganFingerprintAsBitVect(
                mol=mol, radius=2, nBits=pfpsize, useFeatures=useFeatures, useChirality=useChirality)
            fp = np.empty(pfpsize, dtype='float32')
            DataStructs.ConvertToNumpyArray(fp_bit, fp)
        except Exception as e:
            print("Cannot build product fp due to {}".format(e))
            return
        pfp = fp
        rxnfp = pfp - rfp
        return [pfp, rxnfp]
    
    def construct_reaction_graph_with_orifeature(self, old_reactant_smiles, old_product_smiles,reactioninfo=None):
        roles = []
        mols = []
        mol_offsets = []
        edge_list = []
        atom_offset = 0
        mol_ids = []
        node_features = []
        bond_features = []
        
        mol_graph_list = [] 
        
        bond_electrons = []
        lone_pair_electrons = []
        
        from rdkit.Chem import GetPeriodicTable
        tbl = Chem.GetPeriodicTable()

        def count_lone_pairs(atom):
            v = tbl.GetNOuterElecs(atom.GetAtomicNum())
            c = atom.GetFormalCharge()
            b = sum([bond.GetBondTypeAsDouble() for bond in atom.GetBonds()])
            h = atom.GetTotalNumHs()
            return v - c - b - h
        
        num_reactant_smiles = len(old_reactant_smiles)
        num_product_smiles = len(old_product_smiles)
        
        rxn_smi = reactioninfo["rxn_smi"]
        reactant_smi, product_smi = rxn_smi.split('>>')
        reactant_smiles, product_smiles = reactant_smi.split("."), product_smi.split(".")
        
        num_new_reactant_smiles = len(reactant_smiles)
        num_new_product_smiles = len(product_smiles)
              
        try:
            assert num_reactant_smiles == num_new_reactant_smiles, \
                f"Warning! ori reactant number: {num_reactant_smiles}, but rxn_smi: {num_new_reactant_smiles}"
            assert num_product_smiles == num_new_product_smiles, \
                f"Warning! ori product number: {num_product_smiles}, but rxn_smi: {num_new_product_smiles}"
        except AssertionError as e:
            print("AssertionError:", e)
            from ipdb import set_trace;set_trace()

        for smiles in reactant_smiles + product_smiles:
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                mols.append(mol)
            else:
                print(f"Molecule {smiles} parsing error, debug: ")
                from ipdb import set_trace; set_trace()

        num_atoms_total = sum(mol.GetNumAtoms() for mol in mols)
        if num_atoms_total == 0:
            return None
        
        from collections import defaultdict

        mapnum_to_node_indices = defaultdict(list)

        for i, mol in enumerate(mols):
            
            role = 0 if i < len(reactant_smiles) else 1
            num_atoms = mol.GetNumAtoms()
            roles.extend([role] * num_atoms)
            
            for j, atom in enumerate(mol.GetAtoms()):
                feat = self.get_atom_features(atom)
                cal_lone_pair = count_lone_pairs(atom)
                
                node_features.append(feat)
                mol_ids.append(len(mol_offsets))
                lone_pair_electrons.append(cal_lone_pair)
                
                if atom.HasProp('molAtomMapNumber'):
                    mapnum = int(atom.GetProp('molAtomMapNumber'))
                    global_idx = atom_offset + j
                    mapnum_to_node_indices[mapnum].append(global_idx)
                    
            local_edges = []
            for bond in mol.GetBonds():
                feat = self.get_bond_features(bond)
                e = bond.GetBondType()
                
                start = bond.GetBeginAtomIdx()
                end = bond.GetEndAtomIdx()
                
                start += atom_offset
                end += atom_offset
                edge_list.append((start, end))
                edge_list.append((end, start))
                bond_features.append(feat)
                bond_features.append(feat) 
                bond_electrons.append(bt_to_electron[e])
                bond_electrons.append(bt_to_electron[e])

            mol_offsets.append(atom_offset)
            atom_offset += num_atoms
            

        if not edge_list:
            return None

        src, dst = zip(*edge_list)
        dgl_graph = dgl.graph((torch.tensor(src), torch.tensor(dst)), num_nodes=num_atoms_total)

        node_features_tensor = torch.tensor(np.array(node_features), dtype=torch.float32)
        bond_features_tensor = torch.tensor(np.array(bond_features), dtype=torch.float32)

        lone_pair_tensor = torch.tensor(np.array(lone_pair_electrons), dtype=torch.float32)
        bond_electrons_tensor = torch.tensor(np.array(bond_electrons), dtype=torch.float32)
                    
        mol_ids = torch.tensor(mol_ids, dtype=torch.long)
        
        reaction_center_label = torch.zeros(num_atoms_total, dtype=torch.float32)

        for mapnum in reactioninfo.get("core", []):
            for idx in mapnum_to_node_indices.get(mapnum, []):
                reaction_center_label[idx] = 1.0
        
        lg_edits = reactioninfo.get("lg_edits", [])
        core_set = set(reactioninfo["core"])
        filtered_lg = []
        for edit in reactioninfo.get("lg_edits", []):
            a1, a2, before, after = edit.split(':')
            a1, a2 = int(a1), int(a2)
            if {a1, a2} & core_set:
                filtered_lg.append(edit)
        
        reaction_center_bonds = set()
        for edit in reactioninfo.get("core_edits", [])+filtered_lg:
            a1, a2, _, _ = edit.split(":")
            a1, a2 = int(a1), int(a2)
            if a2==0:
                continue
            for idx1 in mapnum_to_node_indices.get(a1, []):
                for idx2 in mapnum_to_node_indices.get(a2, []):
                    if roles[idx1] == roles[idx2] and mol_ids[idx1] == mol_ids[idx2]:
                        reaction_center_bonds.add(frozenset([idx1, idx2]))

        dgl_graph.ndata['features'] = node_features_tensor
        dgl_graph.ndata['mol_id'] = mol_ids
        dgl_graph.edata['features'] = bond_features_tensor
        dgl_graph.edata['bond_electron'] = bond_electrons_tensor
        dgl_graph.ndata["role"] = torch.tensor(roles, dtype=torch.long)
    
        zero_feat = torch.zeros(bond_features_tensor.shape[1])

        dgl_graph = dgl.add_self_loop(
            dgl_graph,
            edge_feat_names=["features", "bond_electron"],
            fill_data={"features": zero_feat, "bond_electron": lone_pair_tensor}
        )
        
        num_edges = dgl_graph.num_edges()
        num_nodes = dgl_graph.num_nodes()
        dgl_graph.edata['bond_electron'][-num_nodes:] = lone_pair_tensor
        
        etype = torch.zeros(num_edges, dtype=torch.long)
        etype[-num_nodes:] = 1
        dgl_graph.edata['etype'] = etype
        
        bond_center_label = torch.zeros(dgl_graph.num_edges(), dtype=torch.float32)
        src, dst = dgl_graph.edges()
        for eid in range(dgl_graph.num_edges()):
            i, j = src[eid].item(), dst[eid].item()
            if frozenset([i, j]) in reaction_center_bonds:
                bond_center_label[eid] = 1.0
        
        dgl_graph.ndata['reaction_center'] = reaction_center_label
        dgl_graph.edata['reaction_center'] = bond_center_label

        return dgl_graph
    
    def _get_id(self, mapping, key):
        if key not in mapping:
            if self.update_global:
                mapping[key] = len(mapping)
            else:
                raise ValueError(f"Unknown key: {key}")
        return mapping[key]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        
        if len(self.ib_reaction_graphs) > 0:
            ib_graph = self.ib_reaction_graphs[idx]
            mol_ids = ib_graph.ndata['mol_id']
            roles = ib_graph.ndata['role']
            unique_mol_ids = mol_ids.unique()
            mol_graphs = []
            for mol_id in unique_mol_ids:
                node_mask = (mol_ids == mol_id)
                src, dst = ib_graph.edges()
                edge_mask = node_mask[src] & node_mask[dst]
                subgraph = dgl.edge_subgraph(ib_graph, edge_mask)
                mol_graphs.append(subgraph)
            mol_graph = dgl.batch(mol_graphs)
        else:
            ib_graph = None
        
        if len(self.pfp) > 0:
            pfp = self.pfp[idx]
        else:
            pfp = None
        
        if len(self.rfp) > 0:
            rfp = self.rfp[idx]
        else:
            rfp = None
            
        if len(self.labels) > 0:
            label = self.labels[idx]
        else:
            label = None
      
        return ib_graph, mol_graph, None, rfp, label
        

def collate_fn(batch):
    
    ib_graphs, mol_graphs, pfps, rfps, labels = zip(*batch)
    
    if not any(x is None for x in mol_graphs):
        batched_mol_graphs = dgl.batch(mol_graphs)
    else:
        batched_mol_graphs = None
    
    if not any(x is None for x in ib_graphs):
        batched_ib_graphs = dgl.batch(ib_graphs)
    else:
        batched_ib_graphs = None
    
    if not any(x is None for x in pfps):
        batched_pfps = torch.stack(pfps)
    else:
        batched_pfps = None
        
    if not any(x is None for x in rfps):
        batched_rfps = torch.stack(rfps)
    else:
        batched_rfps = None
    
    batched_labels = torch.stack(labels)
    
    return (batched_ib_graphs, batched_mol_graphs), (batched_pfps,batched_rfps), batched_labels

def get_data_loader(database_df, batch_size=32, shuffle=True, ib_graph=None, dgl_graph=None, mode='train',device=None):
    if mode != 'train':
        shuffle = False
    cache_path = './'
    cache_path += mode + 'uspto_condition_cache.pkl'
    print(cache_path)
    dataset = ReactionGraphDataset(database_df,ib_graph=ib_graph,dgl_graph=dgl_graph,mode=mode,device=device,cache_path=cache_path)
    return dataset, DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)