/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   http://lammps.sandia.gov, Sandia National Laboratories
   Steve Plimpton, sjplimp@sandia.gov

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: Anders Johansson (Harvard)
------------------------------------------------------------------------- */

#include <cmath>
#include "kokkos.h"
#include "pair_kokkos.h"
#include "atom_kokkos.h"
#include "neighbor.h"
#include "neigh_request.h"
#include "force.h"
#include "comm.h"
#include "memory_kokkos.h"
#include "neighbor.h"
#include "neigh_list_kokkos.h"
#include "error.h"
#include "atom_masks.h"
#include "math_const.h"

#include <pair_nequip_allegro_kokkos.h>
#include <torch/torch.h>
#include <torch/script.h>

#ifdef KOKKOS_ENABLE_CUDA
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#endif

using namespace LAMMPS_NS;
using namespace MathConst;
namespace Kokkos {
  template <>
  struct reduction_identity<s_FEV_FLOAT> {
    KOKKOS_FORCEINLINE_FUNCTION static s_FEV_FLOAT sum() {
      return s_FEV_FLOAT();
    }
  };
}

#define MAXLINE 1024
#define DELTA 4

/* ---------------------------------------------------------------------- */

template<bool nequip_mode>
PairAllegroKokkos<nequip_mode>::PairAllegroKokkos(LAMMPS *lmp) : PairNequIPAllegro<nequip_mode>(lmp)
{
  this->respa_enable = 0;

  this->atomKK = (AtomKokkos *) this->atom;
  this->execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  this->datamask_read = X_MASK | F_MASK | TAG_MASK | TYPE_MASK | ENERGY_MASK | VIRIAL_MASK;
  this->datamask_modify = F_MASK | ENERGY_MASK | VIRIAL_MASK;

  // Initialize cvatom tracking variable
  cvatom_allocated_size = 0;

  // IMPORTANT: Parent class sets centroidstressflag = CENTROID_AVAIL in its constructor,
  // but cvatom is not yet allocated. We temporarily set it to CENTROID_SAME (the default)
  // to prevent LAMMPS from accessing cvatom before init_style() is called.
  // We will set it back to CENTROID_AVAIL in init_style() after allocating cvatom.
  this->centroidstressflag = CENTROID_SAME;
}

/* ----------------------------------------------------------------------
   check if allocated, since class can be destructed when incomplete
------------------------------------------------------------------------- */

template<bool nequip_mode>
PairAllegroKokkos<nequip_mode>::~PairAllegroKokkos()
{
  if (!this->copymode) {
    this->memoryKK->destroy_kokkos(k_eatom,this->eatom);
    this->memoryKK->destroy_kokkos(k_vatom,this->vatom);
  }
}

/* ---------------------------------------------------------------------- */

template<bool nequip_mode>
void PairAllegroKokkos<nequip_mode>::compute(int eflag_in, int vflag_in)
{
  eflag = eflag_in;
  vflag = vflag_in;

  if (neighflag == FULL) this->no_virial_fdotr_compute = 1;

  // ev_init with alloc=0: sets flags and maxeatom/maxvatom, but does NOT allocate
  this->ev_init(eflag,vflag,0);

  // reallocate per-atom arrays with Kokkos memory
  // Follow the pattern from pair_lj_cut_kokkos.cpp
  if (this->eflag_atom) {
    this->memoryKK->destroy_kokkos(k_eatom,this->eatom);
    this->memoryKK->create_kokkos(k_eatom,this->eatom,this->maxeatom,"pair:eatom");
    d_eatom = k_eatom.view<DeviceType>();
  }
  if (this->vflag_atom) {
    this->memoryKK->destroy_kokkos(k_vatom,this->vatom);
    this->memoryKK->create_kokkos(k_vatom,this->vatom,this->maxvatom,"pair:vatom");
    d_vatom = k_vatom.view<DeviceType>();
  }

  // Allocate cvatom for centroid virial if needed (host-side allocation)
  //
  // IMPORTANT: ev_init with alloc=0 updates maxcvatom but does NOT allocate cvatom!
  // So maxcvatom may be larger than the actual allocated size.
  // We use cvatom_allocated_size to track the real allocation size.
  //
  // Since we set centroidstressflag = CENTROID_AVAIL, LAMMPS's
  // compute_centroid_stress_atom may access cvatom at any time.
  if (this->centroidstressflag == CENTROID_AVAIL) {
    // Check if we need to (re)allocate cvatom using our tracked allocation size
    if (this->cvatom == nullptr || this->atom->nmax > this->cvatom_allocated_size) {
      int new_size = this->atom->nmax;
      this->memory->destroy(this->cvatom);
      this->memory->create(this->cvatom, new_size, 9, "pair:cvatom");
      this->cvatom_allocated_size = new_size;
      this->maxcvatom = new_size;  // Also update maxcvatom for consistency

      if (this->cvatom == nullptr) {
        this->error->all(FLERR, "Failed to allocate cvatom in compute");
      }
    }
    // Zero out cvatom - need to include ghost atoms for newton on
    // Do this every step to ensure stale data is cleared
    if (this->cvflag_atom) {
      int n = this->atom->nlocal;
      if (this->force->newton) n += this->atom->nghost;
      // Make sure we don't exceed allocation
      if (n > this->cvatom_allocated_size) {
        this->error->all(FLERR, "cvatom size mismatch in compute");
      }
      for (int i = 0; i < n; i++) {
        for (int j = 0; j < 9; j++) {
          this->cvatom[i][j] = 0.0;
        }
      }
    }
  }

  this->atomKK->sync(this->execution_space,this->datamask_read);
  if (eflag || vflag) this->atomKK->modified(this->execution_space,this->datamask_modify);
  else this->atomKK->modified(this->execution_space,F_MASK);

  x = this->atomKK->k_x.template view<DeviceType>();
  f = this->atomKK->k_f.template view<DeviceType>();
  tag = this->atomKK->k_tag.template view<DeviceType>();
  type = this->atomKK->k_type.template view<DeviceType>();
  nlocal = this->atom->nlocal;
  newton_pair = this->force->newton_pair;
  nall = this->atom->nlocal + this->atom->nghost;

  const int inum = this->list->inum;
  const int ignum = inum + this->atom->nghost;
  NeighListKokkos<DeviceType>* k_list = static_cast<NeighListKokkos<DeviceType>*>(this->list);
  d_ilist = k_list->d_ilist;
  d_numneigh = k_list->d_numneigh;
  d_neighbors = k_list->d_neighbors;

  if (inum==0) return; // empty domain

  this->copymode = 1;


  // build short neighbor list

  const int max_neighs = d_neighbors.extent(1);


  if(d_numneigh_short.extent(0) < inum){
    d_numneigh_short = decltype(d_numneigh_short)();
    d_numneigh_short = Kokkos::View<int*,DeviceType>(Kokkos::ViewAllocateWithoutInitializing("Allegro::numneighs_short") ,inum);
    d_cumsum_numneigh_short = decltype(d_cumsum_numneigh_short)();
    d_cumsum_numneigh_short = Kokkos::View<int*,DeviceType>(Kokkos::ViewAllocateWithoutInitializing("Allegro::cumsum_numneighs_short") ,inum);
  }
  if(d_neighbors_short.extent(0) < inum || d_neighbors_short.extent(1) < max_neighs){
    d_neighbors_short = decltype(d_neighbors_short)();
    d_neighbors_short = Kokkos::View<int**,DeviceType>(Kokkos::ViewAllocateWithoutInitializing("FLARE::neighbors_short") ,inum,max_neighs);
  }

  // compute short neighbor list
  auto d_numneigh_short = this->d_numneigh_short;
  auto d_neighbors_short = this->d_neighbors_short;
  auto d_cumsum_numneigh_short = this->d_cumsum_numneigh_short;
  double cutoff = this->cutoff;
  auto x = this->x;
  auto d_type = this->type;
  auto d_ilist = this->d_ilist;
  auto d_numneigh = this->d_numneigh;
  auto d_neighbors = this->d_neighbors;
  auto f = this->f;
  auto d_eatom = this->d_eatom;
  auto d_type_mapper = this->d_type_mapper;
  auto d_cutoff_matrix = this->d_cutoff_matrix;

  Kokkos::parallel_for("Allegro: Short neighlist", Kokkos::RangePolicy<DeviceType>(0,inum), KOKKOS_LAMBDA(const int ii){
      const int i = d_ilist[ii];
      const X_FLOAT xtmp = x(i,0);
      const X_FLOAT ytmp = x(i,1);
      const X_FLOAT ztmp = x(i,2);

      const int si = d_type[i] - 1;

      const int jnum = d_numneigh[i];
      int inside = 0;
      for (int jj = 0; jj < jnum; jj++) {
        int j = d_neighbors(i,jj);
        j &= NEIGHMASK;

        const int sj = d_type[j] - 1;
        const double ijcut = d_cutoff_matrix(si, sj);

        const X_FLOAT delx = xtmp - x(j,0);
        const X_FLOAT dely = ytmp - x(j,1);
        const X_FLOAT delz = ztmp - x(j,2);
        const F_FLOAT rsq = delx*delx + dely*dely + delz*delz;

        if (rsq < ijcut*ijcut) {
          d_neighbors_short(ii,inside) = j;
          inside++;
        }
      }
      d_numneigh_short(ii) = inside;
  });
  Kokkos::deep_copy(d_cumsum_numneigh_short, d_numneigh_short);

  Kokkos::parallel_scan("Allegro: cumsum shortneighs", Kokkos::RangePolicy<DeviceType>(0,inum), KOKKOS_LAMBDA(const int ii, int& update, const bool is_final){
      const int curr_val = d_cumsum_numneigh_short(ii);
      update += curr_val;
      if(is_final) d_cumsum_numneigh_short(ii) = update;
  });
  int nedges = 0;
  Kokkos::View<int*, Kokkos::HostSpace> nedges_view("Allegro: nedges",1);
  Kokkos::deep_copy(nedges_view, Kokkos::subview(d_cumsum_numneigh_short, Kokkos::make_pair(inum-1, inum)));
  nedges = nedges_view(0);

  double padding_factor = 1.05;

  if(d_edges.extent(1) < nedges || nedges*padding_factor*padding_factor < d_edges.extent(1)){
    d_edges = decltype(d_edges)();
    d_edges = decltype(d_edges)("Allegro: edges", 2, padding_factor*nedges);
  }
  if(d_ij2type.extent(0) < ignum+2 || (ignum+2)*padding_factor*padding_factor < d_ij2type.extent(0)){
    d_ij2type = decltype(d_ij2type)();
    d_ij2type = decltype(d_ij2type)("Allegro: ij2type", padding_factor*ignum+2);
    d_xfloat = decltype(d_xfloat)();
    d_xfloat = decltype(d_xfloat)("Allegro: xfloat", padding_factor*ignum+2, 3);
  }

  auto d_edges = this->d_edges;
  auto d_ij2type = this->d_ij2type;
  auto d_xfloat = this->d_xfloat;

  Kokkos::parallel_for("Allegro: store type mask and x", Kokkos::RangePolicy<DeviceType>(0, ignum), KOKKOS_LAMBDA(const int i){
      d_ij2type(i) = d_type_mapper(d_type(i)-1);
      d_xfloat(i,0) = x(i,0);
      d_xfloat(i,1) = x(i,1);
      d_xfloat(i,2) = x(i,2);
  });

  int max_atoms = d_ij2type.extent(0);
  Kokkos::parallel_for("Allegro: store fake atoms", Kokkos::RangePolicy<DeviceType>(ignum, max_atoms), KOKKOS_LAMBDA(const int i){
      d_ij2type(i) = d_type_mapper(0);
      d_xfloat(i,0) = i==max_atoms-1 ? 100.0 : 0.0;
      d_xfloat(i,1) = 0.0;
      d_xfloat(i,2) = 0.0;
  });

  Kokkos::parallel_for("Allegro: create edges", Kokkos::TeamPolicy<DeviceType>(inum, Kokkos::AUTO()), KOKKOS_LAMBDA(const MemberType team_member){
      const int ii = team_member.league_rank();
      const int i = d_ilist(ii);
      const int startedge = ii==0 ? 0 : d_cumsum_numneigh_short(ii-1);
      Kokkos::parallel_for(Kokkos::TeamVectorRange(team_member, d_numneigh_short(ii)), [&] (const int jj){
          d_edges(0, startedge + jj) = i;
          d_edges(1, startedge + jj) = d_neighbors_short(ii,jj);
      });
  });

  int max_edges = d_edges.extent(1);
  Kokkos::parallel_for("Allegro: store fake edges", Kokkos::RangePolicy<DeviceType>(nedges, max_edges), KOKKOS_LAMBDA(const int i){
      d_edges(0, i) = max_atoms-2;
      d_edges(1, i) = max_atoms-1;
  });

  // Ensure all Kokkos operations are complete before PyTorch reads the data
  Kokkos::fence();

  torch::Tensor ij2type_tensor = torch::from_blob(d_ij2type.data(), {max_atoms}, torch::TensorOptions().dtype(torch::kInt64).device(this->device));
  torch::Tensor edges_tensor = torch::from_blob(d_edges.data(), {2,max_edges}, {(long) d_edges.extent(1),1}, torch::TensorOptions().dtype(torch::kInt64).device(this->device));
  torch::Tensor pos_tensor = torch::from_blob(d_xfloat.data(), {max_atoms,3}, {3,1}, torch::TensorOptions().device(this->device).dtype(this->inputtorchtype));

  // Debug edge output disabled - too verbose
  // if (this->debug_mode) { ... }

  c10::Dict<std::string, torch::Tensor> input;
  input.insert("pos", pos_tensor);
  input.insert("edge_index", edges_tensor);
  input.insert("atom_types", ij2type_tensor);

  auto output = this->call(input);
  torch::Tensor forces_tensor = output.at("forces");
  torch::Tensor atomic_energy_tensor = output.at("atomic_energy");

  // Synchronize PyTorch CUDA stream before Kokkos accesses the tensor data
#ifdef KOKKOS_ENABLE_CUDA
  if (this->device.is_cuda()) {
    c10::cuda::getCurrentCUDAStream(this->device.index()).synchronize();
  }
#endif
  Kokkos::fence();

  UnmanagedFloatView1D d_atomic_energy(atomic_energy_tensor.data_ptr<outputtype>(), inum);
  UnmanagedFloatView2D d_forces(forces_tensor.data_ptr<outputtype>(), ignum, 3);

  // Store forces and compute energy
  // Use the same pattern as standard LAMMPS Kokkos pair styles
  this->eng_vdwl = 0.0;
  auto eflag_atom = this->eflag_atom;
  Kokkos::parallel_reduce("Allegro: store forces",
      Kokkos::RangePolicy<DeviceType>(0, ignum),
      KOKKOS_LAMBDA(const int i, double &eng_vdwl){
        f(i,0) += d_forces(i,0);
        f(i,1) += d_forces(i,1);
        f(i,2) += d_forces(i,2);
        if(eflag_atom && i < inum){
          d_eatom(i) = d_atomic_energy(i);
        }
        if(i < inum){
          eng_vdwl += d_atomic_energy(i);
        }
      },
      this->eng_vdwl
      );

  // Sync eatom from device to host
  if (this->eflag_atom) {
    k_eatom.template modify<DeviceType>();
    k_eatom.template sync<LMPHostType>();
  }

  // Handle global virial - check if model outputs virial
  if(vflag && output.contains("virial")){
    torch::Tensor v_tensor = output.at("virial").cpu();
    if (v_tensor.numel() > 0) {
      auto v = v_tensor.accessor<outputtype, 3>();
      // Convert from 3x3 symmetric tensor format to LAMMPS flattened form
      this->virial[0] = v[0][0][0];
      this->virial[1] = v[0][1][1];
      this->virial[2] = v[0][2][2];
      this->virial[3] = v[0][0][1];
      this->virial[4] = v[0][0][2];
      this->virial[5] = v[0][1][2];
    }
  }

  // Handle per-atom centroid virial (cvflag_atom) for compute centroid/stress/atom
  if (this->cvflag_atom) {
    if (!output.contains("atom_virial")) {
      this->error->all(FLERR,"Pair style allegro/kk: model does not output 'atom_virial', cannot compute centroid/stress/atom");
    }

    // Ensure all GPU operations complete before accessing CPU tensors
    Kokkos::fence();

    torch::Tensor atomic_virial_tensor = output.at("atom_virial").cpu();
    if (atomic_virial_tensor.numel() == 0) {
      this->error->all(FLERR,"Pair style allegro/kk: 'atom_virial' tensor is empty");
    }

    // Get tensor dimensions
    long virial_natoms = atomic_virial_tensor.size(0);

    // Safety check: ensure cvatom is allocated
    if (this->cvatom == nullptr) {
      this->error->all(FLERR,"Pair style allegro/kk: cvatom is NULL but cvflag_atom is set");
    }

    // The model outputs virial for all atoms it received (max_atoms), but we only
    // need local + ghost atoms (ignum). The tensor might be padded with fake atoms.
    // We iterate over ignum atoms (real atoms), which should all be within the tensor bounds.
    auto atomic_virial = atomic_virial_tensor.accessor<outputtype, 3>();

    // Sanity check: ensure we don't access beyond tensor bounds
    long natoms_to_process = ignum;
    if (virial_natoms < ignum) {
      natoms_to_process = virial_natoms;
    }

    // Sanity check: ensure we don't write beyond cvatom bounds (use actual allocated size!)
    if (natoms_to_process > this->cvatom_allocated_size) {
      natoms_to_process = this->cvatom_allocated_size;
    }

    // cvatom is a host array - iterate directly over atoms using atom index i
    // The model outputs are indexed by atom order (0 to ignum-1), same as forces
    // Do NOT use ilist mapping - ilist only has inum entries, not ignum
    for (long i = 0; i < natoms_to_process; ++i) {
      // LAMMPS cvatom 9-component order: xx yy zz xy xz yz yx zx zy
      this->cvatom[i][0] += -atomic_virial[i][0][0];
      this->cvatom[i][1] += -atomic_virial[i][1][1];
      this->cvatom[i][2] += -atomic_virial[i][2][2];
      this->cvatom[i][3] += -atomic_virial[i][0][1];
      this->cvatom[i][4] += -atomic_virial[i][0][2];
      this->cvatom[i][5] += -atomic_virial[i][1][2];
      this->cvatom[i][6] += -atomic_virial[i][1][0];
      this->cvatom[i][7] += -atomic_virial[i][2][0];
      this->cvatom[i][8] += -atomic_virial[i][2][1];
    }
  }

  // Standard per-atom virial (vflag_atom) is not supported
  // Use compute centroid/stress/atom instead
  if(this->vflag_atom) {
    this->error->all(FLERR,"Pair style allegro/kk does not support standard per-atom virial, use compute centroid/stress/atom instead");
  }

  if (this->vflag_fdotr) pair_virial_fdotr_compute(this);

  for(const std::string &output_name : this->custom_output_names){
    this->custom_output.insert_or_assign(output_name, output.at(output_name).detach());
  }


  this->copymode = 0;

}






/* ----------------------------------------------------------------------
   set coeffs for one or more type pairs
------------------------------------------------------------------------- */

template<bool nequip_mode>
void PairAllegroKokkos<nequip_mode>::coeff(int narg, char **arg)
{
  super::coeff(narg,arg);
  int ntypes = this->atom->ntypes;

  d_type_mapper = IntView1D("Allegro: type_mapper", this->type_mapper.size());
  auto h_type_mapper = Kokkos::create_mirror_view(d_type_mapper);
  for(int i = 0; i < this->type_mapper.size(); i++){
    h_type_mapper(i) = this->type_mapper[i];
  }
  Kokkos::deep_copy(d_type_mapper, h_type_mapper);

  d_cutoff_matrix = View2D("Allegro: cutoff_matrix", ntypes, ntypes);
  auto h_cutoff_matrix = Kokkos::create_mirror_view(d_cutoff_matrix);
  for(int i = 0; i < ntypes; i++){
    for(int j = 0; j < ntypes; j++){
      h_cutoff_matrix(i,j) = this->cutoff_matrix[i][j];
      //if (this->comm->me==0) printf("ti=%d tj=%d cut=%.2f\n", i, j, h_cutoff_matrix(i,j));
    }
  }
  Kokkos::deep_copy(d_cutoff_matrix, h_cutoff_matrix);
}

/* ----------------------------------------------------------------------
   init specific to this pair style
------------------------------------------------------------------------- */

template<bool nequip_mode>
void PairAllegroKokkos<nequip_mode>::init_style()
{
  // NOTE: We set centroidstressflag = CENTROID_SAME in constructor to prevent
  // LAMMPS from accessing cvatom before we allocate it. Parent class init_style()
  // may set it to CENTROID_AVAIL, so we need to handle this carefully.

  // Keep centroidstressflag = CENTROID_SAME during parent init
  this->centroidstressflag = CENTROID_SAME;
  super::init_style();
  // Parent class may have set centroidstressflag = CENTROID_AVAIL, reset it
  this->centroidstressflag = CENTROID_SAME;

  // Now allocate cvatom BEFORE setting centroidstressflag = CENTROID_AVAIL
  // Use our own tracking variable instead of maxcvatom (which can be modified by ev_init)
  int new_size = this->atom->nmax;
  this->memory->destroy(this->cvatom);
  this->memory->create(this->cvatom, new_size, 9, "pair:cvatom");
  this->cvatom_allocated_size = new_size;
  this->maxcvatom = new_size;  // Also update maxcvatom for consistency

  // Verify allocation succeeded
  if (this->cvatom == nullptr) {
    this->error->all(FLERR, "Failed to allocate cvatom in init_style");
  }

  // Zero out the allocated memory
  for (int i = 0; i < this->cvatom_allocated_size; i++) {
    for (int j = 0; j < 9; j++) {
      this->cvatom[i][j] = 0.0;
    }
  }

  // NOW it's safe to enable centroid stress support
  this->centroidstressflag = CENTROID_AVAIL;

  auto request = this->neighbor->find_request(this);
  request->set_kokkos_host(std::is_same<DeviceType,LMPHostType>::value &&
      !std::is_same<DeviceType,LMPDeviceType>::value);
  request->set_kokkos_device(std::is_same<DeviceType,LMPDeviceType>::value);

  neighflag = this->lmp->kokkos->neighflag;
  if (neighflag == FULL) {
    this->error->all(FLERR,"pair style allegro/kk requires the 'neigh half' flag due to 'newton on'");
  }
}



namespace LAMMPS_NS {
template class PairAllegroKokkos<false>;
}
