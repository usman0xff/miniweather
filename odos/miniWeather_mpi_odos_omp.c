
//////////////////////////////////////////////////////////////////////////////////////////
// miniWeather
// Author: Matt Norman <normanmr@ornl.gov>  , Oak Ridge National Laboratory
// This code simulates dry, stratified, compressible, non-hydrostatic fluid flows
// For documentation, please see the attached documentation in the "documentation" folder
//
//////////////////////////////////////////////////////////////////////////////////////////

#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <mpi.h>
#include "pnetcdf.h"

#define THREADS_ 50

const double pi        = 3.14159265358979323846264338327;   //Pi
const double grav      = 9.8;                               //Gravitational acceleration (m / s^2)
const double cp        = 1004.;                             //Specific heat of dry air at constant pressure
const double cv        = 717.;                              //Specific heat of dry air at constant volume
const double rd        = 287.;                              //Dry air constant for equation of state (P=rho*rd*T)
const double p0        = 1.e5;                              //Standard pressure at the surface in Pascals
const double C0        = 27.5629410929725921310572974482;   //Constant to translate potential temperature into pressure (P=C0*(rho*theta)**gamma)
const double gamm      = 1.40027894002789400278940027894;   //gamma=cp/Rd , have to call this gamm because "gamma" is taken (I hate C so much)
//Define domain and stability-related constants
const double xlen      = 2.e4;    //Length of the domain in the x-direction (meters)
const double zlen      = 1.e4;    //Length of the domain in the z-direction (meters)
const double hv_beta   = 0.05;    //How strong to diffuse the solution: hv_beta \in [0:1]
const double cfl       = 1.50;    //"Courant, Friedrichs, Lewy" number (for numerical stability)
const double max_speed = 450;     //Assumed maximum wave speed during the simulation (speed of sound + speed of wind) (meter / sec)
float dratio  = 0.4;      //dpu-to-host ratio
const int hs        = 2;          //"Halo" size: number of cells beyond the MPI tasks's domain needed for a full "stencil" of information for reconstruction
const int sten_size = 4;          //Size of the stencil used for interpolation

//Parameters for indexing and flags
const int NUM_VARS = 4;           //Number of fluid state variables
const int ID_DENS  = 0;           //index for density ("rho")
const int ID_UMOM  = 1;           //index for momentum in the x-direction ("rho * u")
const int ID_WMOM  = 2;           //index for momentum in the z-direction ("rho * w")
const int ID_RHOT  = 3;           //index for density * potential temperature ("rho * theta")
const int DIR_X = 1;              //Integer constant to express that this operation is in the x-direction
const int DIR_Z = 2;              //Integer constant to express that this operation is in the z-direction
const int DATA_SPEC_COLLISION       = 1;
const int DATA_SPEC_THERMAL         = 2;
const int DATA_SPEC_GRAVITY_WAVES   = 3;
const int DATA_SPEC_DENSITY_CURRENT = 5;
const int DATA_SPEC_INJECTION       = 6;

const int nqpoints = 3;
const double qpoints [] = { 0.112701665379258311482073460022E0 , 0.500000000000000000000000000000E0 , 0.887298334620741688517926539980E0 };
const double qweights[] = { 0.277777777777777777777777777779E0 , 0.444444444444444444444444444444E0 , 0.277777777777777777777777777779E0 };

///////////////////////////////////////////////////////////////////////////////////////
// BEGIN USER-CONFIGURABLE PARAMETERS
///////////////////////////////////////////////////////////////////////////////////////
//The x-direction length is twice as long as the z-direction length
//So, you'll want to have nx_glob be twice as large as nz_glob
int    const nx_glob       = _NX;            //Number of total cells in the x-direction
int    const nz_glob       = _NZ;            //Number of total cells in the z-direction
double const sim_time      = _SIM_TIME;      //How many seconds to run the simulation
double const output_freq   = _OUT_FREQ;      //How frequently to output data to file (in seconds)
int    const data_spec_int = _DATA_SPEC;     //How to initialize the data
double const dx            = xlen / nx_glob; // grid spacing in the x-direction
double const dz            = zlen / nz_glob; // grid spacing in the x-direction
///////////////////////////////////////////////////////////////////////////////////////
// END USER-CONFIGURABLE PARAMETERS
///////////////////////////////////////////////////////////////////////////////////////

///////////////////////////////////////////////////////////////////////////////////////
// Variables that are initialized but remain static over the course of the simulation
///////////////////////////////////////////////////////////////////////////////////////
double dt;                    //Model time step (seconds)
int    nx, nz;                //Number of local grid cells in the x- and z- dimensions for this MPI task
int    nxh, nxd, nxdl, nxdr;
int    i_beg, k_beg;          //beginning index in the x- and z-directions for this MPI task
int    nranks, myrank;        //Number of MPI ranks and my rank id
int    left_rank, right_rank; //MPI Rank IDs that exist to my left and right in the global domain
int    mainproc;            //Am I the main process (rank == 0)?
double *hy_dens_cell;         //hydrostatic density (vert cell avgs).   Dimensions: (1-hs:nz+hs)
double *hy_dens_theta_cell;   //hydrostatic rho*t (vert cell avgs).     Dimensions: (1-hs:nz+hs)
double *hy_dens_int;          //hydrostatic density (vert cell interf). Dimensions: (1:nz+1)
double *hy_dens_theta_int;    //hydrostatic rho*t (vert cell interf).   Dimensions: (1:nz+1)
double *hy_pressure_int;      //hydrostatic press (vert cell interf).   Dimensions: (1:nz+1)

double *hy_dens_cellh;         //hydrostatic density (vert cell avgs).   Dimensions: (1-hs:nz+hs)
double *hy_dens_theta_cellh;   //hydrostatic rho*t (vert cell avgs).     Dimensions: (1-hs:nz+hs)
double *hy_dens_inth;          //hydrostatic density (vert cell interf). Dimensions: (1:nz+1)
double *hy_dens_theta_inth;    //hydrostatic rho*t (vert cell interf).   Dimensions: (1:nz+1)
double *hy_pressure_inth;      //hydrostatic press (vert cell interf).   Dimensions: (1:nz+1)

double *hy_dens_celldl;         //hydrostatic density (vert cell avgs).   Dimensions: (1-hs:nz+hs)
double *hy_dens_theta_celldl;   //hydrostatic rho*t (vert cell avgs).     Dimensions: (1-hs:nz+hs)
double *hy_dens_intdl;          //hydrostatic density (vert cell interf). Dimensions: (1:nz+1)
double *hy_dens_theta_intdl;    //hydrostatic rho*t (vert cell interf).   Dimensions: (1:nz+1)
double *hy_pressure_intdl;      //hydrostatic press (vert cell interf).   Dimensions: (1:nz+1)

double *hy_dens_celldr;         //hydrostatic density (vert cell avgs).   Dimensions: (1-hs:nz+hs)
double *hy_dens_theta_celldr;   //hydrostatic rho*t (vert cell avgs).     Dimensions: (1-hs:nz+hs)
double *hy_dens_intdr;          //hydrostatic density (vert cell interf). Dimensions: (1:nz+1)
double *hy_dens_theta_intdr;    //hydrostatic rho*t (vert cell interf).   Dimensions: (1:nz+1)
double *hy_pressure_intdr;      //hydrostatic press (vert cell interf).   Dimensions: (1:nz+1)

///////////////////////////////////////////////////////////////////////////////////////
// Variables that are dynamics over the course of the simulation
///////////////////////////////////////////////////////////////////////////////////////
double etime;                 //Elapsed model time
double output_counter;        //Helps determine when it's time to do output
//Runtime variable arrays
double *state;                //Fluid state.             Dimensions: (1-hs:nx+hs,1-hs:nz+hs,NUM_VARS)
double *state_tmp;            //Fluid state.             Dimensions: (1-hs:nx+hs,1-hs:nz+hs,NUM_VARS)
double *flux;                 //Cell interface fluxes.   Dimensions: (nx+1,nz+1,NUM_VARS)
double *tend;                 //Fluid state tendencies.  Dimensions: (nx,nz,NUM_VARS)
double *sendbuf_l;            //Buffer to send data to the left MPI rank
double *sendbuf_r;            //Buffer to send data to the right MPI rank
double *recvbuf_l;            //Buffer to receive data from the left MPI rank
double *recvbuf_r;            //Buffer to receive data from the right MPI rank
double *sendbuf_local;
double *recvbuf_local;
int    num_out = 0;           //The number of outputs performed so far
int    direction_switch = 1;
double *mass0, *te0;            //Initial domain totals for mass and total energy  
double *mass , *te ;            //Domain totals for mass and total energy  

double *stateh;                //Fluid state.             Dimensions: (1-hs:nx+hs,1-hs:nz+hs,NUM_VARS)
double *state_tmph;            //Fluid state.             Dimensions: (1-hs:nx+hs,1-hs:nz+hs,NUM_VARS)
double *fluxh;                 //Cell interface fluxes.   Dimensions: (nx+1,nz+1,NUM_VARS)
double *tendh;                 //Fluid state tendencies.  Dimensions: (nx,nz,NUM_VARS)

double *statedl;                //Fluid state.             Dimensions: (1-hs:nx+hs,1-hs:nz+hs,NUM_VARS)
double *state_tmpdl;            //Fluid state.             Dimensions: (1-hs:nx+hs,1-hs:nz+hs,NUM_VARS)
double *fluxdl;                 //Cell interface fluxes.   Dimensions: (nx+1,nz+1,NUM_VARS)
double *tenddl;                 //Fluid state tendencies.  Dimensions: (nx,nz,NUM_VARS)

double *statedr;                //Fluid state.             Dimensions: (1-hs:nx+hs,1-hs:nz+hs,NUM_VARS)
double *state_tmpdr;            //Fluid state.             Dimensions: (1-hs:nx+hs,1-hs:nz+hs,NUM_VARS)
double *fluxdr;                 //Cell interface fluxes.   Dimensions: (nx+1,nz+1,NUM_VARS)
double *tenddr;                 //Fluid state tendencies.  Dimensions: (nx,nz,NUM_VARS)

//How is this not in the standard?!
double dmin( double a , double b ) { if (a<b) {return a;} else {return b;} };


//Declaring the functions defined after "main"
void   init                 ( int *argc , char ***argv );
void   finalize             ( );
void   injection            ( double x , double z , double *r , double *u , double *w , double *t , double *hr , double *ht );
void   density_current      ( double x , double z , double *r , double *u , double *w , double *t , double *hr , double *ht );
void   gravity_waves        ( double x , double z , double *r , double *u , double *w , double *t , double *hr , double *ht );
void   thermal              ( double x , double z , double *r , double *u , double *w , double *t , double *hr , double *ht );
void   collision            ( double x , double z , double *r , double *u , double *w , double *t , double *hr , double *ht );
void   hydro_const_theta    ( double z                   , double *r , double *t );
void   hydro_const_bvfreq   ( double z , double bv_freq0 , double *r , double *t );
double sample_ellipse_cosine( double x , double z , double amp , double x0 , double z0 , double xrad , double zrad );
void   output               ( double *state , double etime );
void   ncwrap               ( int ierr , int line );
void   perform_timestep     ( double **stateh  , double **state_tmph  , double **fluxh  , double **tendh  ,
                              double **statedl , double **state_tmpdl , double **fluxdl , double **tenddl ,
                              double **statedr , double **state_tmpdr , double **fluxdr , double **tenddr ,
                              double dt );
void   semi_discrete_step   ( double **state_inith  , double **state_forcingh  , double **state_outh  ,
                              double **state_initdl , double **state_forcingdl , double **state_outdl ,
                              double **state_initdr , double **state_forcingdr , double **state_outdr ,
                              double dt , int dir  ,
                              double **fluxh  , double **tendh  , 
                              double **fluxdl , double **tenddl , 
                              double **fluxdr , double **tenddr );
//#pragma omp declare target
void   compute_tendencies_x ( double *state , double *flux , double *tend , double dt, int nx_, int nz, int hs, double *, double *);
void   compute_tendencies_z ( double *state , double *flux , double *tend , double dt, int nx_, int nz, int hs,
                              double *, double *, double *);
void   set_halo_values_x    ( double *statedl, double *dtatedr , int nxdl, int nxdr, int nz, int hs, int nranks, int, int,
                              double *, double *, double *, double *, int myrank);
void   set_halo_values_z    ( double *state , int nx_, int nz, int hs, double *hy_dens_cell);
//#pragma omp end declare target
void   reductions           ( double *mass , double *te );


void dump_(const char *label, double *buf, int xx, int zz) {
#if 0
  puts(label);
  for (int v_ = 3; v_ < NUM_VARS; ++v_) {
  printf("var %d\n", v_);
  for (int i_ = 0; i_ < zz; ++i_) {
	  for (int j_ = 0; j_ < xx; ++j_) {
		  int inds = v_*zz*xx + i_*xx+j_;
		  printf("%0.2e ", buf[inds]);
		  //printf("%d ", inds);
		  //printf("%8.5f ", buf[inds]);
	  }
	  puts("");
  }
  }
#endif
}


void gather(double *state, double *statedl, double* stateh, double* statedr)
{
  for (int var = 0; var < NUM_VARS; ++var) {

    for (int i = 0; i < nz+2*hs; ++i) {
      for (int j = 0; j < nxdl+2*hs; ++j) {
         int to   = var*(nx  +2*hs)*(nz+2*hs) + i*(nx  +2*hs) + j;
         int from = var*(nxdl+2*hs)*(nz+2*hs) + i*(nxdl+2*hs) + j;
         state[to]     = statedl[from];
         state_tmp[to] = state_tmpdl[from];
        //if (myrank == 1 && var == 3) printf("%d ", from);
      }
      //if (myrank == 1 && var == 3) puts("");
    }
    
    for (int i = 0; i < nz+2*hs; ++i) {
      for (int j = 0; j < nxh; ++j) {
         int to   = var*(nx +2*hs)*(nz+2*hs) + i*(nx +2*hs) + j + hs+nxdl;
         int from = var*(nxh+2*hs)*(nz+2*hs) + i*(nxh+2*hs) + hs+j;
        state[to]     = stateh[from];
        state_tmp[to] = state_tmph[from];
      }
    }
    
    for (int i = 0; i < nz+2*hs; ++i) {
      for (int j = 0; j < nxdr+hs; ++j) {
         int to   = var*(nx  +2*hs)*(nz+2*hs) + i*(nx  +2*hs) + j + hs+nxdl + nxh;
         int from = var*(nxdr+2*hs)*(nz+2*hs) + i*(nxdr+2*hs) + hs+j;
         state[to]     = statedr[from];
         state_tmp[to] = state_tmpdr[from];
      }
    }
  }
}

void distribute(double *state, double *statedl, double* stateh, double* statedr)
{
  for (int var = 0; var < NUM_VARS; ++var) {

    for (int i = 0; i < nz+2*hs; ++i) {
      for (int j = 0; j < nxdl; ++j) {
         int from = var*(nx  +2*hs)*(nz+2*hs) + i*(nx  +2*hs) + hs+j;
         int to   = var*(nxdl+2*hs)*(nz+2*hs) + i*(nxdl+2*hs) + hs+j;
         statedl[to]     = state[from];
         //state_tmpdl[to] = state_tmp[from];
        //if (myrank == 1 && var == 3) printf("%d ", to);
      }
      //if (myrank == 1 && var == 3) puts("");
    }
    
    for (int i = 0; i < nz+2*hs; ++i) {
      for (int j = 0; j < nxh; ++j) {
         int from = var*(nx +2*hs)*(nz+2*hs) + i*(nx +2*hs) + j + hs+nxdl;
         int to   = var*(nxh+2*hs)*(nz+2*hs) + i*(nxh+2*hs) + hs+j;
        stateh[to]     = state[from];
        //state_tmph[to] = state_tmp[from];
      }
    }
    
    for (int i = 0; i < nz+2*hs; ++i) {
      for (int j = 0; j < nxdr; ++j) {
         int from = var*(nx  +2*hs)*(nz+2*hs) + i*(nx  +2*hs) + j + hs+nxdl + nxh;
         int to   = var*(nxdr+2*hs)*(nz+2*hs) + i*(nxdr+2*hs) + hs+j;
         statedr[to]     = state[from];
         //state_tmpdr[to] = state_tmp[from];
        //if (myrank == 1 && var == 3) printf("%0.2e ", statedr[to]);
        //if (myrank == 1 && var == 3) printf("%d ", from);
      }
      //if (myrank == 1 && var == 3) puts("");
    }
  }

}


///////////////////////////////////////////////////////////////////////////////////////
// THE MAIN PROGRAM STARTS HERE
///////////////////////////////////////////////////////////////////////////////////////

struct profiler {
  double halo_x_mpi;
  double halo_x_omp;
  double halo_x_wait;
  double tend_x;
  double tend_x_launch;
  double tend_x_host;
  double tend_x_wait;
  double halo_tend_z;
  double halo_tend_z_launch;
  double halo_tend_z_host;
  double halo_tend_z_wait;
  double compute;
  double compute_launch;
  double compute_host;
  double compute_wait;
};

struct profiler prof;

int main(int argc, char **argv) {

  if (argc < 2) {
    puts("error! please provide dratio argument: ./miniweather 0.325");
    return -1;
  }

  dratio = atof(argv[1]);

  if (dratio > 1 || dratio < 0) {
    puts("error! dratio provided out of range. Should be between 0 and 1");
    return -1;
  }

  init( &argc , &argv );

  if (mainproc) {
    prof.halo_x_mpi = 0;
	prof.halo_x_omp = 0;
	prof.halo_x_wait = 0;
	prof.tend_x = 0;
	prof.tend_x_launch = 0;
	prof.tend_x_host = 0;
	prof.tend_x_wait = 0;
	prof.halo_tend_z = 0;
	prof.halo_tend_z_launch = 0;
	prof.halo_tend_z_host = 0;
	prof.halo_tend_z_wait = 0;
	prof.compute = 0;
	prof.compute_launch = 0;
	prof.compute_host = 0;
	prof.compute_wait = 0;
  }

  //Output the initial state
  if (output_freq >= 0) output(state,etime); // FIXME
  // distribute all data to buffers
  distribute(state, statedl, stateh, statedr);
  //distribute(state_tmp, state_tmpdl, state_tmph, state_tmpdr);

#pragma omp target enter data map(to:statedl[0:NUM_VARS*(nz+2*hs)*(nxdl+2*hs)])
#pragma omp target enter data map(to:statedr[0:NUM_VARS*(nz+2*hs)*(nxdr+2*hs)])
#pragma omp target enter data map(to:state_tmpdl[0:NUM_VARS*(nz+2*hs)*(nxdl+2*hs)])
#pragma omp target enter data map(to:state_tmpdr[0:NUM_VARS*(nz+2*hs)*(nxdr+2*hs)])
#pragma omp target enter data map(to:fluxdl[0:NUM_VARS*(nz+1)*(nxdl+1)])
#pragma omp target enter data map(to:fluxdr[0:NUM_VARS*(nz+1)*(nxdr+1)])
#pragma omp target enter data map(to:tenddl[0:NUM_VARS*(nz)*(nxdl)])
#pragma omp target enter data map(to:tenddr[0:NUM_VARS*(nz)*(nxdr)])
#pragma omp target enter data map(to:hy_dens_cell[0:nz+2*hs])
#pragma omp target enter data map(to:hy_dens_theta_cell[0:nz+2*hs])
#pragma omp target enter data map(to:hy_dens_int[0:nz+1])
#pragma omp target enter data map(to:hy_dens_theta_int[0:nz+1])
#pragma omp target enter data map(to:hy_pressure_int[0:nz+1])
#pragma omp target enter data map(to:sendbuf_l[0:NUM_VARS*hs*nz])
#pragma omp target enter data map(to:sendbuf_r[0:NUM_VARS*hs*nz])
#pragma omp target enter data map(to:recvbuf_l[0:NUM_VARS*hs*nz])
#pragma omp target enter data map(to:recvbuf_r[0:NUM_VARS*hs*nz])
#pragma omp target enter data map(to:sendbuf_local[0:NUM_VARS*2*hs*(nz+2*hs)])
#pragma omp target enter data map(to:recvbuf_local[0:NUM_VARS*2*hs*(nz+2*hs)])

#pragma omp target update to(statedl[0:NUM_VARS*(nz+2*hs)*(nxdl+2*hs)])
#pragma omp target update to(statedr[0:NUM_VARS*(nz+2*hs)*(nxdr+2*hs)])
#pragma omp target update to(state_tmpdl[0:NUM_VARS*(nz+2*hs)*(nxdl+2*hs)])
#pragma omp target update to(state_tmpdr[0:NUM_VARS*(nz+2*hs)*(nxdr+2*hs)])
#pragma omp target update to(fluxdl[0:NUM_VARS*(nz+1)*(nxdl+1)])
#pragma omp target update to(fluxdr[0:NUM_VARS*(nz+1)*(nxdr+1)])
#pragma omp target update to(tenddl[0:NUM_VARS*(nz)*(nxdl)])
#pragma omp target update to(tenddr[0:NUM_VARS*(nz)*(nxdr)])
#pragma omp target update to(hy_dens_cell[0:nz+2*hs])
#pragma omp target update to(hy_dens_theta_cell[0:nz+2*hs])
#pragma omp target update to(hy_dens_int[0:nz+1])
#pragma omp target update to(hy_dens_theta_int[0:nz+1])
#pragma omp target update to(hy_pressure_int[0:nz+1])
#pragma omp target update to(sendbuf_l[0:NUM_VARS*hs*nz])
#pragma omp target update to(sendbuf_r[0:NUM_VARS*hs*nz])
#pragma omp target update to(recvbuf_l[0:NUM_VARS*hs*nz])
#pragma omp target update to(recvbuf_r[0:NUM_VARS*hs*nz])



  ////////////////////////////////////////////////////
  // MAIN TIME STEP LOOP
  ////////////////////////////////////////////////////
  double t_start = MPI_Wtime();
  while (etime < sim_time) {
    //If the time step leads to exceeding the simulation time, shorten it for the last step
    if (etime + dt > sim_time) { dt = sim_time - etime; }
    //Perform a single time step
    perform_timestep(&stateh, &state_tmph ,&fluxh ,&tendh ,
                     &statedl,&state_tmpdl,&fluxdl,&tenddl,
                     &statedr,&state_tmpdr,&fluxdr,&tenddr, dt);
    //Inform the user
#ifndef NO_INFORM
    //if (mainproc) { printf( "Elapsed Time: %lf / %lf\n", etime , sim_time ); }
#endif
    //Update the elapsed time and output counter
    etime = etime + dt;
    output_counter = output_counter + dt;
    //If it's time for output, reset the counter, and do output

    if (output_freq >= 0 && output_counter >= output_freq) {
#pragma omp target update from(statedl[0:NUM_VARS*(nz+2*hs)*(nxdl+2*hs)])
#pragma omp target update from(statedr[0:NUM_VARS*(nz+2*hs)*(nxdr+2*hs)])
      gather(state, statedl, stateh, statedr);

      output_counter = output_counter - output_freq;
      output(state,etime);
    }
  }
  if (mainproc) {
    printf(">> time: %0.3f seconds\n", MPI_Wtime() - t_start);
  }

  //Final reductions for mass, kinetic energy, and total energy
#pragma omp target update from(statedl[0:NUM_VARS*(nz+2*hs)*(nxdl+2*hs)])
#pragma omp target update from(statedr[0:NUM_VARS*(nz+2*hs)*(nxdr+2*hs)])
  gather(state, statedl, stateh, statedr);
  reductions(mass,te);

  if (mainproc) {
    //printf( "d_mass: %le\n" , (*mass - *mass0)/ *mass0 );
    //printf( "d_te:   %le\n" , (*te   - *te0  )/ *te0   );

	puts("----------------------------------------");
	puts("Profile");
	puts("-------");
	printf("  halo x mpi  : %10.3f seconds\n", prof.halo_x_mpi);
	printf("  halo x omp  : %10.3f seconds\n", prof.halo_x_omp);
	printf("  tend x      : %10.3f seconds\n", prof.tend_x    );
	printf("    launch        : %10.3f seconds\n", prof.tend_x_launch);
	printf("    host          : %10.3f seconds\n", prof.tend_x_host);
	printf("    wait          : %10.3f seconds\n", prof.tend_x_wait);
	printf("  halo tend z : %10.3f seconds\n", prof.halo_tend_z);
	printf("    launch        : %10.3f seconds\n", prof.halo_tend_z_launch);
	printf("    host          : %10.3f seconds\n", prof.halo_tend_z_host);
	printf("    wait          : %10.3f seconds\n", prof.halo_tend_z_wait);
	printf("  compute     : %10.3f seconds\n", prof.compute);
	printf("    launch        : %10.3f seconds\n", prof.compute_launch);
	printf("    host          : %10.3f seconds\n", prof.compute_host);
	printf("    wait          : %10.3f seconds\n", prof.compute_wait);
	puts("----------------------------------------");
  }
#pragma omp target exit  data map(delete:statedl[0:NUM_VARS*(nz+2*hs)*(nxdl+2*hs)])
#pragma omp target exit  data map(delete:statedr[0:NUM_VARS*(nz+2*hs)*(nxdr+2*hs)])
#pragma omp target exit  data map(delete:state_tmpdl[0:NUM_VARS*(nz+2*hs)*(nxdl+2*hs)])
#pragma omp target exit  data map(delete:state_tmpdr[0:NUM_VARS*(nz+2*hs)*(nxdr+2*hs)])
#pragma omp target exit  data map(delete:fluxdl[0:NUM_VARS*(nz+1)*(nxdl+1)])
#pragma omp target exit  data map(delete:fluxdr[0:NUM_VARS*(nz+1)*(nxdr+1)])
#pragma omp target exit  data map(delete:tenddl[0:NUM_VARS*(nz)*(nxdl)])
#pragma omp target exit  data map(delete:tenddr[0:NUM_VARS*(nz)*(nxdr)])
#pragma omp target exit  data map(delete:hy_dens_cell[0:nz+2*hs])
#pragma omp target exit  data map(delete:hy_dens_theta_cell[0:nz+2*hs])
#pragma omp target exit  data map(delete:hy_dens_int[0:nz+1])
#pragma omp target exit  data map(delete:hy_dens_theta_int[0:nz+1])
#pragma omp target exit  data map(delete:hy_pressure_int[0:nz+1])
#pragma omp target exit  data map(delete:sendbuf_l[0:NUM_VARS*hs*nz])
#pragma omp target exit  data map(delete:sendbuf_r[0:NUM_VARS*hs*nz])
#pragma omp target exit  data map(delete:recvbuf_l[0:NUM_VARS*hs*nz])
#pragma omp target exit  data map(delete:recvbuf_r[0:NUM_VARS*hs*nz])
#pragma omp target exit  data map(delete:sendbuf_local[0:NUM_VARS*2*hs*(nz+2*hs)])
#pragma omp target exit  data map(delete:recvbuf_local[0:NUM_VARS*2*hs*(nz+2*hs)])

  finalize();
}


//Performs a single dimensionally split time step using a simple low-storage three-stage Runge-Kutta time integrator
//The dimensional splitting is a second-order-accurate alternating Strang splitting in which the
//order of directions is alternated each time step.
//The Runge-Kutta method used here is defined as follows:
// q*     = q[n] + dt/3 * rhs(q[n])
// q**    = q[n] + dt/2 * rhs(q*  )
// q[n+1] = q[n] + dt/1 * rhs(q** )
void perform_timestep     ( double **stateh  , double **state_tmph  , double **fluxh  , double **tendh  ,
                              double **statedl , double **state_tmpdl , double **fluxdl , double **tenddl ,
                              double **statedr , double **state_tmpdr , double **fluxdr , double **tenddr ,
                              double dt ) {
  if (direction_switch) {
    //x-direction first
    semi_discrete_step( stateh  , stateh  , state_tmph  ,
                        statedl , statedl , state_tmpdl ,
                        statedr , statedr , state_tmpdr ,
                        dt / 3 , DIR_X ,
                        fluxh  , tendh  ,
                        fluxdl , tenddl ,
                        fluxdr , tenddr );
    semi_discrete_step( stateh  , state_tmph  , state_tmph  ,
                        statedl , state_tmpdl , state_tmpdl ,
                        statedr , state_tmpdr , state_tmpdr ,
                        dt / 2 , DIR_X ,
                        fluxh  , tendh  ,
                        fluxdl , tenddl ,
                        fluxdr , tenddr );
    semi_discrete_step( stateh  , state_tmph  , stateh  ,
                        statedl , state_tmpdl , statedl ,
                        statedr , state_tmpdr , statedr ,
                        dt / 1 , DIR_X ,
                        fluxh  , tendh  ,
                        fluxdl , tenddl ,
                        fluxdr , tenddr );
    //z-direction second
    semi_discrete_step( stateh  , stateh  , state_tmph  ,
                        statedl , statedl , state_tmpdl ,
                        statedr , statedr , state_tmpdr ,
                        dt / 3 , DIR_Z ,
                        fluxh  , tendh  ,
                        fluxdl , tenddl ,
                        fluxdr , tenddr );
    semi_discrete_step( stateh  , state_tmph  , state_tmph  ,
                        statedl , state_tmpdl , state_tmpdl ,
                        statedr , state_tmpdr , state_tmpdr ,
                        dt / 2 , DIR_Z ,
                        fluxh  , tendh  ,
                        fluxdl , tenddl ,
                        fluxdr , tenddr );
    semi_discrete_step( stateh  , state_tmph  , stateh  ,
                        statedl , state_tmpdl , statedl ,
                        statedr , state_tmpdr , statedr ,
                        dt / 1 , DIR_Z ,
                        fluxh  , tendh  ,
                        fluxdl , tenddl ,
                        fluxdr , tenddr );

  } else {
    //z-direction second
    semi_discrete_step( stateh  , stateh  , state_tmph  ,
                        statedl , statedl , state_tmpdl ,
                        statedr , statedr , state_tmpdr ,
                        dt / 3 , DIR_Z ,
                        fluxh  , tendh  ,
                        fluxdl , tenddl ,
                        fluxdr , tenddr );
    semi_discrete_step( stateh  , state_tmph  , state_tmph  ,
                        statedl , state_tmpdl , state_tmpdl ,
                        statedr , state_tmpdr , state_tmpdr ,
                        dt / 2 , DIR_Z ,
                        fluxh  , tendh  ,
                        fluxdl , tenddl ,
                        fluxdr , tenddr );
    semi_discrete_step( stateh  , state_tmph  , stateh  ,
                        statedl , state_tmpdl , statedl ,
                        statedr , state_tmpdr , statedr ,
                        dt / 1 , DIR_Z ,
                        fluxh  , tendh  ,
                        fluxdl , tenddl ,
                        fluxdr , tenddr );
    //x-direction first
    semi_discrete_step( stateh  , stateh  , state_tmph  ,
                        statedl , statedl , state_tmpdl ,
                        statedr , statedr , state_tmpdr ,
                        dt / 3 , DIR_X ,
                        fluxh  , tendh  ,
                        fluxdl , tenddl ,
                        fluxdr , tenddr );
    semi_discrete_step( stateh  , state_tmph  , state_tmph  ,
                        statedl , state_tmpdl , state_tmpdl ,
                        statedr , state_tmpdr , state_tmpdr ,
                        dt / 2 , DIR_X ,
                        fluxh  , tendh  ,
                        fluxdl , tenddl ,
                        fluxdr , tenddr );
    semi_discrete_step( stateh  , state_tmph  , stateh  ,
                        statedl , state_tmpdl , statedl ,
                        statedr , state_tmpdr , statedr ,
                        dt / 1 , DIR_X ,
                        fluxh  , tendh  ,
                        fluxdl , tenddl ,
                        fluxdr , tenddr );
  }
  if (direction_switch) { direction_switch = 0; } else { direction_switch = 1; }
}


//Perform a single semi-discretized step in time with the form:
//state_out = state_init + dt * rhs(state_forcing)
//Meaning the step starts from state_init, computes the rhs using state_forcing, and stores the result in state_out
void semi_discrete_step( double **state_inith  , double **state_forcingh  , double **state_outh  ,
                         double **state_initdl , double **state_forcingdl , double **state_outdl ,
                         double **state_initdr , double **state_forcingdr , double **state_outdr ,
                         double dt , int dir ,
                         double **fluxh  , double **tendh  ,
                         double **fluxdl , double **tenddl ,
                         double **fluxdr , double **tenddr
						 ) {
  int i, k, ll, inds, indt, indw;
  double x, z, wpert, dist, x0, z0, xrad, zrad, amp;
  double t_tmp, t_tmp_;
double *state_initdl_ = *state_initdl;
double *state_initdr_ = *state_initdr;
double *state_outdl_ = *state_outdl;
double *state_outdr_ = *state_outdr;
double *state_forcingdl_ = *state_forcingdl;
double *state_forcingdr_ = *state_forcingdr;
double *fluxdl_ = *fluxdl;
double *fluxdr_ = *fluxdr;
double *tenddl_ = *tenddl;
double *tenddr_ = *tenddr;
double *hy_dens_cell_ = hy_dens_cell;
double *hy_dens_theta_cell_ = hy_dens_theta_cell;
double *hy_dens_int_ = hy_dens_int;
double *hy_dens_theta_int_ = hy_dens_theta_int;
double *hy_pressure_int_   = hy_pressure_int;
double *sendbuf_l_ = sendbuf_l;
double *sendbuf_r_ = sendbuf_r;
double *recvbuf_l_ = recvbuf_l;
double *recvbuf_r_ = recvbuf_r;

//#pragma omp parallel
{
//#pragma omp single
{
//#pragma omp task 
{

  if        (dir == DIR_X) {

    //Set the halo values for this MPI task's fluid state in the x-direction
    if (mainproc) t_tmp = MPI_Wtime();
//#pragma omp task
#pragma omp target map(to:nxdl,nxdr,nz,hs,nranks,left_rank,right_rank,myrank)
    set_halo_values_x(state_forcingdl_, state_forcingdr_, nxdl, nxdr, nz, hs, nranks, left_rank, right_rank,
                      sendbuf_l_, sendbuf_r_, recvbuf_l_, recvbuf_r_,myrank);
    if (mainproc) {
      prof.halo_x_mpi += MPI_Wtime() - t_tmp;
	  t_tmp = MPI_Wtime();
	}
#if 0 // send separately or pack/uncpack
    for (int var = 0; var < NUM_VARS; ++var) {
      for (int i = 0; i < nz+2*hs; ++i) {
        for (int j = 0; j < hs; ++j) {
           int to_, from_;
           to_   = var*(nxdl+2*hs)*(nz+2*hs) + i*(nxdl+2*hs) + nxdl+hs + j;
           from_ = var*(nxh +2*hs)*(nz+2*hs) + i*(nxh +2*hs) +      hs + j;
           (*state_forcingdl)[to_] = (*state_forcingh)[from_];
#pragma omp target update to(  state_forcingdl_[  to_:1])
           from_ = var*(nxdl+2*hs)*(nz+2*hs) + i*(nxdl+2*hs) + nxdl    + j;
           to_   = var*(nxh +2*hs)*(nz+2*hs) + i*(nxh +2*hs)           + j;
#pragma omp target update from(state_forcingdl_[from_:1])
           (*state_forcingh)[to_] = (*state_forcingdl)[from_];
    
    
           to_   = var*(nxdr+2*hs)*(nz+2*hs) + i*(nxdr+2*hs) +         + j;
           from_ = var*(nxh +2*hs)*(nz+2*hs) + i*(nxh +2*hs) + nxh     + j;
           (*state_forcingdr)[to_] = (*state_forcingh)[from_];
#pragma omp target update to(  state_forcingdr_[  to_:1])
           from_ = var*(nxdr+2*hs)*(nz+2*hs) + i*(nxdr+2*hs) +      hs + j;
           to_   = var*(nxh +2*hs)*(nz+2*hs) + i*(nxh +2*hs) + nxh +hs + j;
#pragma omp target update from(state_forcingdr_[from_:1])
           (*state_forcingh)[to_] = (*state_forcingdr)[from_];
    
        }
      }
    }
#else // send separately or pack/uncpack
//#pragma omp task
#pragma omp target nowait
{
    for (int var = 0; var < NUM_VARS; ++var) {
      for (int i = 0; i < nz+2*hs; ++i) {
        for (int j = 0; j < hs; ++j) {
          int to_, from_;
          to_   = var*(nz+2*hs)*(2*hs) + i*(2*hs)      + j;
          from_ = var*(nxdl+2*hs)*(nz+2*hs) + i*(nxdl+2*hs) + nxdl    + j;
          recvbuf_local[to_] = state_forcingdl_[from_];
          to_   = var*(nz+2*hs)*(2*hs) + i*(2*hs) + hs + j;
          from_ = var*(nxdr+2*hs)*(nz+2*hs) + i*(nxdr+2*hs) +      hs + j;
          recvbuf_local[to_] = state_forcingdr_[from_];
        }
      }
	}

}
    for (int var = 0; var < NUM_VARS; ++var) {
      for (int i = 0; i < nz+2*hs; ++i) {
        for (int j = 0; j < hs; ++j) {
          int to_, from_;
          to_   = var*(nz+2*hs)*(2*hs) + i*(2*hs)      + j;
		  from_ = var*(nxh +2*hs)*(nz+2*hs) + i*(nxh +2*hs) +      hs + j;
          sendbuf_local[to_] = (*state_forcingh)[from_];
          to_   = var*(nz+2*hs)*(2*hs) + i*(2*hs) + hs + j;
          from_ = var*(nxh +2*hs)*(nz+2*hs) + i*(nxh +2*hs) + nxh     + j;
          sendbuf_local[to_] = (*state_forcingh)[from_];
        }
      }
	}
#pragma omp taskwait
#pragma omp target update to(  sendbuf_local[0:2*hs*(nz+2*hs)*NUM_VARS]) //nowait
#pragma omp target update from(recvbuf_local[0:2*hs*(nz+2*hs)*NUM_VARS]) //nowait
//#pragma omp taskwait

//#pragma omp task
#pragma omp target nowait
{
    for (int var = 0; var < NUM_VARS; ++var) {
      for (int i = 0; i < nz+2*hs; ++i) {
        for (int j = 0; j < hs; ++j) {
          int to_, from_;
          to_   = var*(nxdl+2*hs)*(nz+2*hs) + i*(nxdl+2*hs) + nxdl+hs + j;
          from_ = var*(nz+2*hs)*(2*hs) + i*(2*hs)      + j;
          state_forcingdl_[to_] = sendbuf_local[from_];
          to_   = var*(nxdr+2*hs)*(nz+2*hs) + i*(nxdr+2*hs) +         + j;
          from_ = var*(nz+2*hs)*(2*hs) + i*(2*hs) + hs + j;
          state_forcingdr_[to_] = sendbuf_local[from_];
        }
      }
	}
}
    for (int var = 0; var < NUM_VARS; ++var) {
      for (int i = 0; i < nz+2*hs; ++i) {
        for (int j = 0; j < hs; ++j) {
          int to_, from_;
          to_   = var*(nxh +2*hs)*(nz+2*hs) + i*(nxh +2*hs)           + j;
          from_ = var*(nz+2*hs)*(2*hs) + i*(2*hs)      + j;
          (*state_forcingh)[to_] = recvbuf_local[from_];
          to_   = var*(nxh +2*hs)*(nz+2*hs) + i*(nxh +2*hs) + nxh +hs + j;
          from_   = var*(nz+2*hs)*(2*hs) + i*(2*hs) + hs + j;
          (*state_forcingh)[to_] = recvbuf_local[from_];
        }
      }
	}
#endif // send separately or pack/uncpack
#pragma omp taskwait
    if (mainproc) {
      prof.halo_x_omp += MPI_Wtime() - t_tmp;
	  t_tmp = MPI_Wtime();
	}
    //Compute the time tendencies for the fluid state in the x-direction
#pragma omp target nowait
{
    compute_tendencies_x(state_forcingdl_,fluxdl_,tenddl_,dt,nxdl, nz, hs, hy_dens_cell_, hy_dens_theta_cell_);
    compute_tendencies_x(state_forcingdr_,fluxdr_,tenddr_,dt,nxdr, nz, hs, hy_dens_cell_, hy_dens_theta_cell_);
}
    if (mainproc) {
      prof.tend_x_launch += MPI_Wtime() - t_tmp;
      t_tmp_ = MPI_Wtime();
	}
    compute_tendencies_x(*state_forcingh, *fluxh, *tendh, dt,nxh, nz, hs, hy_dens_cell_, hy_dens_theta_cell_ );
    if (mainproc) {
      prof.tend_x_host += MPI_Wtime() - t_tmp_;
      t_tmp_ = MPI_Wtime();
	}
#pragma omp taskwait
    if (mainproc) {
      prof.tend_x_wait += MPI_Wtime() - t_tmp_;
      prof.tend_x      += MPI_Wtime() - t_tmp;
	  t_tmp = MPI_Wtime();
	}
  } else if (dir == DIR_Z) {
    if (mainproc) {
	  t_tmp = MPI_Wtime();
	}
#pragma omp target map(to:nxdl,nxdr,myrank) nowait
{
    //Set the halo values for this MPI task's fluid state in the z-direction
    set_halo_values_z(state_forcingdl_, nxdl, nz, hs, hy_dens_cell_);
    set_halo_values_z(state_forcingdr_, nxdr, nz, hs, hy_dens_cell_);
    //Compute the time tendencies for the fluid state in the z-direction
    compute_tendencies_z(state_forcingdl_,fluxdl_,tenddl_,dt,nxdl, nz, hs,
                         hy_dens_int_, hy_dens_theta_int_, hy_pressure_int_);
    compute_tendencies_z(state_forcingdr_,fluxdr_,tenddr_,dt,nxdr, nz, hs,
                         hy_dens_int_, hy_dens_theta_int_, hy_pressure_int_);
}
    if (mainproc) {
      prof.halo_tend_z_launch += MPI_Wtime() - t_tmp;
      t_tmp_ = MPI_Wtime();
	}
    set_halo_values_z(*state_forcingh,  nxh, nz, hs, hy_dens_cell_ );

    compute_tendencies_z(*state_forcingh ,*fluxh ,*tendh ,dt,nxh, nz, hs,
                         hy_dens_int_, hy_dens_theta_int_, hy_pressure_int_);
    if (mainproc) {
      prof.halo_tend_z_host += MPI_Wtime() - t_tmp_;
      t_tmp_ = MPI_Wtime();
	}
#pragma omp taskwait
    if (mainproc) {
      prof.halo_tend_z_wait += MPI_Wtime() - t_tmp_;
      prof.halo_tend_z      += MPI_Wtime() - t_tmp;
	  t_tmp = MPI_Wtime();
	}
  }
  /////////////////////////////////////////////////
  // TODO: THREAD ME
  /////////////////////////////////////////////////
  //Apply the tendencies to the fluid state
  if (mainproc) {
    t_tmp  = MPI_Wtime();
  }
#pragma omp target nowait // TODO
{
#pragma omp parallel for private(inds,indt,x,z,x0,z0,xrad,zrad,amp,dist,wpert,indw) collapse(3)
  for (ll=0; ll<NUM_VARS; ll++) {
    for (k=0; k<nz; k++) {
      for (i=0; i<nxdl; i++) {
        if (data_spec_int == DATA_SPEC_GRAVITY_WAVES) {
          puts("error!!! spec gravity is not supported yet!");
          // there is stuff here... You just can't see it
		  break;
        }
        inds = ll*(nz+2*hs)*(nxdl+2*hs) + (k+hs)*(nxdl+2*hs) + i+hs;
        indt = ll*nz*nxdl + k*nxdl + i;
        state_outdl_[inds] = state_initdl_[inds] + dt * tenddl_[indt];
      }
    }
  }
#pragma omp parallel for private(inds,indt,x,z,x0,z0,xrad,zrad,amp,dist,wpert,indw) collapse(3)
  for (ll=0; ll<NUM_VARS; ll++) {
    for (k=0; k<nz; k++) {
      for (i=0; i<nxdr; i++) {
        if (data_spec_int == DATA_SPEC_GRAVITY_WAVES) {
          puts("error!!! spec gravity is not supported yet!");
          // there is stuff here... You just can't see it
        }
        inds = ll*(nz+2*hs)*(nxdr+2*hs) + (k+hs)*(nxdr+2*hs) + i+hs;
        indt = ll*nz*nxdr + k*nxdr + i;
        state_outdr_[inds] = state_initdr_[inds] + dt * tenddr_[indt];
      }
    }
  }
} /* omp target */
  if (mainproc) {
    prof.compute_launch += MPI_Wtime() - t_tmp;
  }

  if (mainproc) {
    t_tmp_  = MPI_Wtime();
  }
#pragma omp parallel for private(inds,indt,x,z,x0,z0,xrad,zrad,amp,dist,wpert,indw) collapse(3) //num_threads(THREADS_)
  for (ll=0; ll<NUM_VARS; ll++) {
    for (k=0; k<nz; k++) {
      for (i=0; i<nxh; i++) {
        if (data_spec_int == DATA_SPEC_GRAVITY_WAVES) {
          puts("error!!! spec gravity is not supported yet!");
		  break;
          // there is stuff here... You just can't see it
        }
        inds = ll*(nz+2*hs)*(nxh+2*hs) + (k+hs)*(nxh+2*hs) + i+hs;
        indt = ll*nz*nxh + k*nxh + i;
        (*state_outh)[inds] = (*state_inith)[inds] + dt * (*tendh)[indt];
      }
    }
  }
  if (mainproc) {
    prof.compute_host += MPI_Wtime() - t_tmp_;
    t_tmp_ = MPI_Wtime();
  }
#pragma omp taskwait
  if (mainproc) {
    prof.compute_wait += MPI_Wtime() - t_tmp_;
    prof.compute      += MPI_Wtime() - t_tmp;
  }
} // omp task
} // omp single
} // omp parallel
}


//Compute the time tendencies of the fluid state using forcing in the x-direction
//Since the halos are set in a separate routine, this will not require MPI
//First, compute the flux vector at each cell interface in the x-direction (including hyperviscosity)
//Then, compute the tendencies using those fluxes
//#pragma omp declare target
void compute_tendencies_x( double *state , double *flux , double *tend , double dt, int nx_, int nz, int hs,
                           double *hy_dens_cell, double *hy_dens_theta_cell) {
  int    i,k,ll,s,inds,indf1,indf2,indt;
  double r,u,w,t,p, stencil[4], d3_vals[NUM_VARS], vals[NUM_VARS], hv_coef;
  //Compute the hyperviscosity coefficient
  hv_coef = -hv_beta * dx / (16*dt);
  /////////////////////////////////////////////////
  // TODO: THREAD ME
  /////////////////////////////////////////////////
  //Compute fluxes in the x-direction for each cell
#pragma omp parallel for private(inds,stencil,vals,d3_vals,r,u,w,t,p,ll,s) collapse(2) //num_threads(THREADS_)
  for (k=0; k<nz; k++) {
    for (i=0; i<nx_+1; i++) { // FIXME nx
      //Use fourth-order interpolation from four cell averages to compute the value at the interface in question
      for (ll=0; ll<NUM_VARS; ll++) {
        for (s=0; s < sten_size; s++) {
          inds = ll*(nz+2*hs)*(nx_+2*hs) + (k+hs)*(nx_+2*hs) + i+s; // FIXME nx
          stencil[s] = state[inds];
        }
        //Fourth-order-accurate interpolation of the state
        vals[ll] = -stencil[0]/12 + 7*stencil[1]/12 + 7*stencil[2]/12 - stencil[3]/12;
        //First-order-accurate interpolation of the third spatial derivative of the state (for artificial viscosity)
        d3_vals[ll] = -stencil[0] + 3*stencil[1] - 3*stencil[2] + stencil[3];
      }

      //Compute density, u-wind, w-wind, potential temperature, and pressure (r,u,w,t,p respectively)
      r = vals[ID_DENS] + hy_dens_cell[k+hs];
      u = vals[ID_UMOM] / r;
      w = vals[ID_WMOM] / r;
      t = ( vals[ID_RHOT] + hy_dens_theta_cell[k+hs] ) / r;
      p = C0*pow((r*t),gamm);

	  // FIXME nx
      //Compute the flux vector
      flux[ID_DENS*(nz+1)*(nx_+1) + k*(nx_+1) + i] = r*u     - hv_coef*d3_vals[ID_DENS];
      flux[ID_UMOM*(nz+1)*(nx_+1) + k*(nx_+1) + i] = r*u*u+p - hv_coef*d3_vals[ID_UMOM];
      flux[ID_WMOM*(nz+1)*(nx_+1) + k*(nx_+1) + i] = r*u*w   - hv_coef*d3_vals[ID_WMOM];
      flux[ID_RHOT*(nz+1)*(nx_+1) + k*(nx_+1) + i] = r*u*t   - hv_coef*d3_vals[ID_RHOT];
    }
  }

  /////////////////////////////////////////////////
  // TODO: THREAD ME
  /////////////////////////////////////////////////
  //Use the fluxes to compute tendencies for each cell
#pragma omp parallel for private(indt,indf1,indf2) collapse(3) //num_threads(THREADS_)
  for (ll=0; ll<NUM_VARS; ll++) {
    for (k=0; k<nz; k++) {
      for (i=0; i<nx_; i++) {
        indt  = ll* nz   * nx_    + k* nx_    + i  ;
        indf1 = ll*(nz+1)*(nx_+1) + k*(nx_+1) + i  ;
        indf2 = ll*(nz+1)*(nx_+1) + k*(nx_+1) + i+1;
        tend[indt] = -( flux[indf2] - flux[indf1] ) / dx;
      }
    }
  }
}
//#pragma omp end declare target


//Compute the time tendencies of the fluid state using forcing in the z-direction
//Since the halos are set in a separate routine, this will not require MPI
//First, compute the flux vector at each cell interface in the z-direction (including hyperviscosity)
//Then, compute the tendencies using those fluxes
void compute_tendencies_z( double *state , double *flux , double *tend , double dt, int nx_, int nz, int hs,
		double *hy_dens_int, double *hy_dens_theta_int, double *hy_pressure_int) {
  int    i,k,ll,s, inds, indf1, indf2, indt;
  double r,u,w,t,p, stencil[4], d3_vals[NUM_VARS], vals[NUM_VARS], hv_coef;
  //Compute the hyperviscosity coefficient
  hv_coef = -hv_beta * dz / (16*dt);
  /////////////////////////////////////////////////
  // TODO: THREAD ME
  /////////////////////////////////////////////////
  //Compute fluxes in the x-direction for each cell
#pragma omp parallel for private(inds,stencil,vals,d3_vals,r,u,w,t,p,ll,s) collapse(2) //num_threads(THREADS_)
  for (k=0; k<nz+1; k++) {
    for (i=0; i<nx_; i++) {
      //Use fourth-order interpolation from four cell averages to compute the value at the interface in question
      for (ll=0; ll<NUM_VARS; ll++) {

        for (s=0; s<sten_size; s++) {
          inds = ll*(nz+2*hs)*(nx_+2*hs) + (k+s)*(nx_+2*hs) + i+hs;
          stencil[s] = state[inds];
        }
        //Fourth-order-accurate interpolation of the state
        vals[ll] = -stencil[0]/12 + 7*stencil[1]/12 + 7*stencil[2]/12 - stencil[3]/12;
        //First-order-accurate interpolation of the third spatial derivative of the state
        d3_vals[ll] = -stencil[0] + 3*stencil[1] - 3*stencil[2] + stencil[3];
      }


      //Compute density, u-wind, w-wind, potential temperature, and pressure (r,u,w,t,p respectively)
      r = vals[ID_DENS] + hy_dens_int[k];
      u = vals[ID_UMOM] / r;
      w = vals[ID_WMOM] / r;
      t = ( vals[ID_RHOT] + hy_dens_theta_int[k] ) / r;
      p = C0*pow((r*t),gamm) - hy_pressure_int[k];
      //Enforce vertical boundary condition and exact mass conservation
      if (k == 0 || k == nz) {
        w                = 0;
        d3_vals[ID_DENS] = 0;
      }

      //Compute the flux vector with hyperviscosity
      flux[ID_DENS*(nz+1)*(nx_+1) + k*(nx_+1) + i] = r*w     - hv_coef*d3_vals[ID_DENS];
      flux[ID_UMOM*(nz+1)*(nx_+1) + k*(nx_+1) + i] = r*w*u   - hv_coef*d3_vals[ID_UMOM];
      flux[ID_WMOM*(nz+1)*(nx_+1) + k*(nx_+1) + i] = r*w*w+p - hv_coef*d3_vals[ID_WMOM];
      flux[ID_RHOT*(nz+1)*(nx_+1) + k*(nx_+1) + i] = r*w*t   - hv_coef*d3_vals[ID_RHOT];
    }
  }

  /////////////////////////////////////////////////
  // TODO: THREAD ME
  /////////////////////////////////////////////////
  //Use the fluxes to compute tendencies for each cell
#pragma omp parallel for private(indt,indf1,indf2,inds) collapse(3) //num_threads(THREADS_)
  for (ll=0; ll<NUM_VARS; ll++) {
    for (k=0; k<nz; k++) {
      for (i=0; i<nx_; i++) {
        indt  = ll* nz   * nx_    + k* nx_    + i  ;
        indf1 = ll*(nz+1)*(nx_+1) + (k  )*(nx_+1) + i;
        indf2 = ll*(nz+1)*(nx_+1) + (k+1)*(nx_+1) + i;
        tend[indt] = -( flux[indf2] - flux[indf1] ) / dz;
        if (ll == ID_WMOM) {
          inds = ID_DENS*(nz+2*hs)*(nx_+2*hs) + (k+hs)*(nx_+2*hs) + i+hs;
          tend[indt] = tend[indt] - state[inds]*grav;
        }
      }
    }
  }
}

void do_mpi(double *statedl, double *statedr, int nxdl, int nxdr, int nz, int hs, int left_rank, int right_rank,
            double *sendbuf_l, double *sendbuf_r, double *recvbuf_l, double *recvbuf_r, int myrank) {
  int k, ll, ind_r, ind_u, ind_t, i, s, ierr;
  double z;
    MPI_Request req_r[2], req_s[2];

    //Prepost receives
    ierr = MPI_Irecv(recvbuf_l,hs*nz*NUM_VARS,MPI_DOUBLE, left_rank,0,MPI_COMM_WORLD,&req_r[0]);
    ierr = MPI_Irecv(recvbuf_r,hs*nz*NUM_VARS,MPI_DOUBLE,right_rank,1,MPI_COMM_WORLD,&req_r[1]);

    //Pack the send buffers TODO
#pragma omp parallel for collapse(2)
    for (ll=0; ll<NUM_VARS; ll++) {
      for (k=0; k<nz; k++) {
        for (s=0; s<hs; s++) {
          sendbuf_l[ll*nz*hs + k*hs + s] = statedl[ll*(nz+2*hs)*(nxdl+2*hs) + (k+hs)*(nxdl+2*hs) + hs  +s];
          sendbuf_r[ll*nz*hs + k*hs + s] = statedr[ll*(nz+2*hs)*(nxdr+2*hs) + (k+hs)*(nxdr+2*hs) + nxdr+s];
        }
      }
    }

    //Fire off the sends
    ierr = MPI_Isend(sendbuf_l,hs*nz*NUM_VARS,MPI_DOUBLE, left_rank,1,MPI_COMM_WORLD,&req_s[0]);
    ierr = MPI_Isend(sendbuf_r,hs*nz*NUM_VARS,MPI_DOUBLE,right_rank,0,MPI_COMM_WORLD,&req_s[1]);

	//puts("wait..");
    //Wait for receives to finish
    ierr = MPI_Waitall(2,req_r,MPI_STATUSES_IGNORE); // FIXME
	//puts("done!");

    //Unpack the receive buffers
#pragma omp parallel for collapse(3)
    for (ll=0; ll<NUM_VARS; ll++) {
      for (k=0; k<nz; k++) {
        for (s=0; s<hs; s++) {
          statedl[ll*(nz+2*hs)*(nxdl+2*hs) + (k+hs)*(nxdl+2*hs) + s        ] = recvbuf_l[ll*nz*hs + k*hs + s];
          statedr[ll*(nz+2*hs)*(nxdr+2*hs) + (k+hs)*(nxdr+2*hs) + nxdr+hs+s] = recvbuf_r[ll*nz*hs + k*hs + s];
        }
      }
    }

    //Wait for sends to finish
    ierr = MPI_Waitall(2,req_s,MPI_STATUSES_IGNORE); // FIXME
}

//#pragma omp declare target
void set_halo_values_x( double *statedl, double *statedr, int nxdl, int nxdr, int nz, int hs, int nranks, int left_rank, int right_rank,
                        double *sendbuf_l, double *sendbuf_r, double *recvbuf_l, double *recvbuf_r, int myrank) {
  int k, ll, ind_r, ind_u, ind_t, i, s, ierr;
  double z;

  // TODO
  if (nranks == 1) {
    puts("error!!! single mpi proc is not supported yet!");
	return;
  } else {
    do_mpi(statedl, statedr, nxdl, nxdr, nz, hs, left_rank, right_rank,
           sendbuf_l, sendbuf_r, recvbuf_l, recvbuf_r, myrank);
  }
  // TODO
  if (data_spec_int == DATA_SPEC_INJECTION) {
    puts("error!!! spec injection not supported yet!");
  }
}
//#pragma omp end declare target



//Set this MPI task's halo values in the z-direction. This does not require MPI because there is no MPI
//decomposition in the vertical direction
//#pragma omp declare target
void set_halo_values_z( double *state , int nx_, int nz, int hs, double *hy_dens_cell) {
  int          i, ll;
  const double mnt_width = xlen/8;
  double       x, xloc, mnt_deriv;

  /////////////////////////////////////////////////
  // TODO: THREAD ME
  /////////////////////////////////////////////////
#pragma omp parallel for collapse(2) //num_threads(THREADS_)
  for (ll=0; ll<NUM_VARS; ll++) {
    for (i=0; i<nx_+2*hs; i++) {

      if (ll == ID_WMOM) {
        state[ll*(nz+2*hs)*(nx_+2*hs) + (0      )*(nx_+2*hs) + i] = 0.;
        state[ll*(nz+2*hs)*(nx_+2*hs) + (1      )*(nx_+2*hs) + i] = 0.;
        state[ll*(nz+2*hs)*(nx_+2*hs) + (nz+hs  )*(nx_+2*hs) + i] = 0.;
        state[ll*(nz+2*hs)*(nx_+2*hs) + (nz+hs+1)*(nx_+2*hs) + i] = 0.;
      } else if (ll == ID_UMOM) {
        state[ll*(nz+2*hs)*(nx_+2*hs) + (0      )*(nx_+2*hs) + i] = state[ll*(nz+2*hs)*(nx_+2*hs) + (hs     )*(nx_+2*hs) + i] / hy_dens_cell[hs     ] * hy_dens_cell[0      ];
        state[ll*(nz+2*hs)*(nx_+2*hs) + (1      )*(nx_+2*hs) + i] = state[ll*(nz+2*hs)*(nx_+2*hs) + (hs     )*(nx_+2*hs) + i] / hy_dens_cell[hs     ] * hy_dens_cell[1      ];
        state[ll*(nz+2*hs)*(nx_+2*hs) + (nz+hs  )*(nx_+2*hs) + i] = state[ll*(nz+2*hs)*(nx_+2*hs) + (nz+hs-1)*(nx_+2*hs) + i] / hy_dens_cell[nz+hs-1] * hy_dens_cell[nz+hs  ];
        state[ll*(nz+2*hs)*(nx_+2*hs) + (nz+hs+1)*(nx_+2*hs) + i] = state[ll*(nz+2*hs)*(nx_+2*hs) + (nz+hs-1)*(nx_+2*hs) + i] / hy_dens_cell[nz+hs-1] * hy_dens_cell[nz+hs+1];
      } else {
        state[ll*(nz+2*hs)*(nx_+2*hs) + (0      )*(nx_+2*hs) + i] = state[ll*(nz+2*hs)*(nx_+2*hs) + (hs     )*(nx_+2*hs) + i];
        state[ll*(nz+2*hs)*(nx_+2*hs) + (1      )*(nx_+2*hs) + i] = state[ll*(nz+2*hs)*(nx_+2*hs) + (hs     )*(nx_+2*hs) + i];
        state[ll*(nz+2*hs)*(nx_+2*hs) + (nz+hs  )*(nx_+2*hs) + i] = state[ll*(nz+2*hs)*(nx_+2*hs) + (nz+hs-1)*(nx_+2*hs) + i];
        state[ll*(nz+2*hs)*(nx_+2*hs) + (nz+hs+1)*(nx_+2*hs) + i] = state[ll*(nz+2*hs)*(nx_+2*hs) + (nz+hs-1)*(nx_+2*hs) + i];
      }
    }
  }
}
//#pragma omp end declare target


void init( int *argc , char ***argv ) {
  int    i, k, ii, kk, ll, ierr, inds, i_end;
  double x, z, r, u, w, t, hr, ht, nper;

  ierr = MPI_Init(argc,argv);

  ierr = MPI_Comm_size(MPI_COMM_WORLD,&nranks);
  ierr = MPI_Comm_rank(MPI_COMM_WORLD,&myrank);
  nper = ( (double) nx_glob ) / nranks;
  i_beg = round( nper* (myrank)    );
  i_end = round( nper*((myrank)+1) )-1;
  nx = i_end - i_beg + 1;

  nxh  = (int)(nx*(1-dratio));
  nxd  = (int)(nx*(  dratio));
  nxdl = (int)(nxd / 2.0f);
  nxdr = (int)(nxd / 2.0f);


  left_rank  = myrank - 1;
  if (left_rank == -1) left_rank = nranks-1;
  right_rank = myrank + 1;
  if (right_rank == nranks) right_rank = 0;


  ////////////////////////////////////////////////////////////////////////////////
  ////////////////////////////////////////////////////////////////////////////////
  // YOU DON'T NEED TO ALTER ANYTHING BELOW THIS POINT IN THE CODE
  ////////////////////////////////////////////////////////////////////////////////
  ////////////////////////////////////////////////////////////////////////////////

  //Vertical direction isn't MPI-ized, so the rank's local values = the global values
  k_beg = 0;
  nz = nz_glob;
  mainproc = (myrank == 0);

  mass               = (double *) malloc(sizeof(double));
  mass0              = (double *) malloc(sizeof(double));
  te                 = (double *) malloc(sizeof(double));
  te0                = (double *) malloc(sizeof(double));
  //Allocate the model data
  state              = (double *) malloc( (nx+2*hs)*(nz+2*hs)*NUM_VARS*sizeof(double) );
  state_tmp          = (double *) malloc( (nx+2*hs)*(nz+2*hs)*NUM_VARS*sizeof(double) );
  flux               = (double *) malloc( (nx+1)*(nz+1)*NUM_VARS*sizeof(double) );
  tend               = (double *) malloc( nx*nz*NUM_VARS*sizeof(double) );
  hy_dens_cell       = (double *) malloc( (nz+2*hs)*sizeof(double) );
  hy_dens_theta_cell = (double *) malloc( (nz+2*hs)*sizeof(double) );
  hy_dens_int        = (double *) malloc( (nz+1)*sizeof(double) );
  hy_dens_theta_int  = (double *) malloc( (nz+1)*sizeof(double) );
  hy_pressure_int    = (double *) malloc( (nz+1)*sizeof(double) );
  sendbuf_l          = (double *) malloc( hs*nz*NUM_VARS*sizeof(double) );
  sendbuf_r          = (double *) malloc( hs*nz*NUM_VARS*sizeof(double) );
  recvbuf_l          = (double *) malloc( hs*nz*NUM_VARS*sizeof(double) );
  recvbuf_r          = (double *) malloc( hs*nz*NUM_VARS*sizeof(double) );

  sendbuf_local      = (double *) malloc( 2*hs*(nz+2*hs)*NUM_VARS*sizeof(double) );
  recvbuf_local      = (double *) malloc( 2*hs*(nz+2*hs)*NUM_VARS*sizeof(double) );

  //Host allocations
  stateh              = (double *) malloc( (nxh+2*hs)*(nz+2*hs)*NUM_VARS*sizeof(double) );
  state_tmph          = (double *) malloc( (nxh+2*hs)*(nz+2*hs)*NUM_VARS*sizeof(double) );
  fluxh               = (double *) malloc( (nxh+1)*(nz+1)*NUM_VARS*sizeof(double) );
  tendh               = (double *) malloc( nxh*nz*NUM_VARS*sizeof(double) );
  hy_dens_cellh       = (double *) malloc( (nz+2*hs)*sizeof(double) );
  hy_dens_theta_cellh = (double *) malloc( (nz+2*hs)*sizeof(double) );
  hy_dens_inth        = (double *) malloc( (nz+1)*sizeof(double) );
  hy_dens_theta_inth  = (double *) malloc( (nz+1)*sizeof(double) );
  hy_pressure_inth    = (double *) malloc( (nz+1)*sizeof(double) );

  //DPU allocations left
  statedl              = (double *) malloc( (nxdl+2*hs)*(nz+2*hs)*NUM_VARS*sizeof(double) );
  state_tmpdl          = (double *) malloc( (nxdl+2*hs)*(nz+2*hs)*NUM_VARS*sizeof(double) );
  fluxdl               = (double *) malloc( (nxdl+1)*(nz+1)*NUM_VARS*sizeof(double) );
  tenddl               = (double *) malloc( nxdl*nz*NUM_VARS*sizeof(double) );
  hy_dens_celldl       = (double *) malloc( (nz+2*hs)*sizeof(double) );
  hy_dens_theta_celldl = (double *) malloc( (nz+2*hs)*sizeof(double) );
  hy_dens_intdl        = (double *) malloc( (nz+1)*sizeof(double) );
  hy_dens_theta_intdl  = (double *) malloc( (nz+1)*sizeof(double) );
  hy_pressure_intdl    = (double *) malloc( (nz+1)*sizeof(double) );

  //DPU allocations right
  statedr              = (double *) malloc( (nxdr+2*hs)*(nz+2*hs)*NUM_VARS*sizeof(double) );
  state_tmpdr          = (double *) malloc( (nxdr+2*hs)*(nz+2*hs)*NUM_VARS*sizeof(double) );
  fluxdr               = (double *) malloc( (nxdr+1)*(nz+1)*NUM_VARS*sizeof(double) );
  tenddr               = (double *) malloc( nxdr*nz*NUM_VARS*sizeof(double) );
  hy_dens_celldr       = (double *) malloc( (nz+2*hs)*sizeof(double) );
  hy_dens_theta_celldr = (double *) malloc( (nz+2*hs)*sizeof(double) );
  hy_dens_intdr        = (double *) malloc( (nz+1)*sizeof(double) );
  hy_dens_theta_intdr  = (double *) malloc( (nz+1)*sizeof(double) );
  hy_pressure_intdr    = (double *) malloc( (nz+1)*sizeof(double) );



  //Define the maximum stable time step based on an assumed maximum wind speed
  dt = dmin(dx,dz) / max_speed * cfl;
  //Set initial elapsed model time and output_counter to zero
  etime = 0.;
  output_counter = 0.;

  //If I'm the main process in MPI, display some grid information
  if (mainproc) {
    puts("----------------------------------------");
    printf( "nx_glob, nz_glob: %5d %5d\n", nx_glob, nz_glob);
    printf( "nx,nz           : %5d %5d\n", nx,nz);
    printf( "nxh,nxd         : %5d %5d [%d,%d]\n", nxh,nxd,nxdl,nxdr);
    printf( "dx,dz           : %5.3lf %5.3lf\n",dx,dz);
    printf( "dt              : %0.5lf\n",dt);
    puts("----------------------------------------");
	printf( "ratio      :  %0.5f\n", dratio);
	printf( "state      : %5d [%5d+2*%d] x %5d [%5d+2*%d] x %d\n",     nx  +2*hs, nx,   hs, nz+2*hs, nz, hs, NUM_VARS);
	printf( "state host : %5d [%5d+2*%d] x %5d [%5d+2*%d] x %d\n",     nxh +2*hs, nxh,  hs, nz+2*hs, nz, hs, NUM_VARS);
	printf( "state  dpu : %5d [%5d+2*%d] x %5d [%5d+2*%d] x %d x 2\n", nxdl+2*hs, nxdl, hs, nz+2*hs, nz, hs, NUM_VARS);
    puts("----------------------------------------");
  }
  //Want to make sure this info is displayed before further output
  ierr = MPI_Barrier(MPI_COMM_WORLD);

  //////////////////////////////////////////////////////////////////////////
  // Initialize the cell-averaged fluid state via Gauss-Legendre quadrature
  //////////////////////////////////////////////////////////////////////////
  for (k=0; k<nz+2*hs; k++) {
    for (i=0; i<nx+2*hs; i++) {
      //Initialize the state to zero
      for (ll=0; ll<NUM_VARS; ll++) {
        inds = ll*(nz+2*hs)*(nx+2*hs) + k*(nx+2*hs) + i;
        state[inds] = 0.;
      }
      //Use Gauss-Legendre quadrature to initialize a hydrostatic balance + temperature perturbation
      for (kk=0; kk<nqpoints; kk++) {
        for (ii=0; ii<nqpoints; ii++) {
          //Compute the x,z location within the global domain based on cell and quadrature index
          x = (i_beg + i-hs+0.5)*dx + (qpoints[ii]-0.5)*dx;
          z = (k_beg + k-hs+0.5)*dz + (qpoints[kk]-0.5)*dz;

          //Set the fluid state based on the user's specification
          if (data_spec_int == DATA_SPEC_COLLISION      ) { collision      (x,z,&r,&u,&w,&t,&hr,&ht); }
          if (data_spec_int == DATA_SPEC_THERMAL        ) { thermal        (x,z,&r,&u,&w,&t,&hr,&ht); }
          if (data_spec_int == DATA_SPEC_GRAVITY_WAVES  ) { gravity_waves  (x,z,&r,&u,&w,&t,&hr,&ht); }
          if (data_spec_int == DATA_SPEC_DENSITY_CURRENT) { density_current(x,z,&r,&u,&w,&t,&hr,&ht); }
          if (data_spec_int == DATA_SPEC_INJECTION      ) { injection      (x,z,&r,&u,&w,&t,&hr,&ht); }

          //Store into the fluid state array
          inds = ID_DENS*(nz+2*hs)*(nx+2*hs) + k*(nx+2*hs) + i;
          state[inds] = state[inds] + r                         * qweights[ii]*qweights[kk];
          inds = ID_UMOM*(nz+2*hs)*(nx+2*hs) + k*(nx+2*hs) + i;
          state[inds] = state[inds] + (r+hr)*u                  * qweights[ii]*qweights[kk];
          inds = ID_WMOM*(nz+2*hs)*(nx+2*hs) + k*(nx+2*hs) + i;
          state[inds] = state[inds] + (r+hr)*w                  * qweights[ii]*qweights[kk];
          inds = ID_RHOT*(nz+2*hs)*(nx+2*hs) + k*(nx+2*hs) + i;
          state[inds] = state[inds] + ( (r+hr)*(t+ht) - hr*ht ) * qweights[ii]*qweights[kk];
        }
      }
      for (ll=0; ll<NUM_VARS; ll++) {
        inds = ll*(nz+2*hs)*(nx+2*hs) + k*(nx+2*hs) + i;
        state_tmp[inds] = state[inds];
      }
    }
  }
  //Compute the hydrostatic background state over vertical cell averages
  for (k=0; k<nz+2*hs; k++) {
    hy_dens_cell      [k] = 0.;
    hy_dens_theta_cell[k] = 0.;
    for (kk=0; kk<nqpoints; kk++) {
      z = (k_beg + k-hs+0.5)*dz;
      //Set the fluid state based on the user's specification
      if (data_spec_int == DATA_SPEC_COLLISION      ) { collision      (0.,z,&r,&u,&w,&t,&hr,&ht); }
      if (data_spec_int == DATA_SPEC_THERMAL        ) { thermal        (0.,z,&r,&u,&w,&t,&hr,&ht); }
      if (data_spec_int == DATA_SPEC_GRAVITY_WAVES  ) { gravity_waves  (0.,z,&r,&u,&w,&t,&hr,&ht); }
      if (data_spec_int == DATA_SPEC_DENSITY_CURRENT) { density_current(0.,z,&r,&u,&w,&t,&hr,&ht); }
      if (data_spec_int == DATA_SPEC_INJECTION      ) { injection      (0.,z,&r,&u,&w,&t,&hr,&ht); }
      hy_dens_cell      [k] = hy_dens_cell      [k] + hr    * qweights[kk];
      hy_dens_theta_cell[k] = hy_dens_theta_cell[k] + hr*ht * qweights[kk];
    }
  }
  //Compute the hydrostatic background state at vertical cell interfaces
  for (k=0; k<nz+1; k++) {
    z = (k_beg + k)*dz;
      if (data_spec_int == DATA_SPEC_COLLISION      ) { collision      (0.,z,&r,&u,&w,&t,&hr,&ht); }
      if (data_spec_int == DATA_SPEC_THERMAL        ) { thermal        (0.,z,&r,&u,&w,&t,&hr,&ht); }
      if (data_spec_int == DATA_SPEC_GRAVITY_WAVES  ) { gravity_waves  (0.,z,&r,&u,&w,&t,&hr,&ht); }
      if (data_spec_int == DATA_SPEC_DENSITY_CURRENT) { density_current(0.,z,&r,&u,&w,&t,&hr,&ht); }
      if (data_spec_int == DATA_SPEC_INJECTION      ) { injection      (0.,z,&r,&u,&w,&t,&hr,&ht); }
    hy_dens_int      [k] = hr;
    hy_dens_theta_int[k] = hr*ht;
    hy_pressure_int  [k] = C0*pow((hr*ht),gamm);
  }
}


//This test case is initially balanced but injects fast, cold air from the left boundary near the model top
//x and z are input coordinates at which to sample
//r,u,w,t are output density, u-wind, w-wind, and potential temperature at that location
//hr and ht are output background hydrostatic density and potential temperature at that location
void injection( double x , double z , double *r , double *u , double *w , double *t , double *hr , double *ht ) {
  hydro_const_theta(z,hr,ht);
  *r = 0.;
  *t = 0.;
  *u = 0.;
  *w = 0.;
}


//Initialize a density current (falling cold thermal that propagates along the model bottom)
//x and z are input coordinates at which to sample
//r,u,w,t are output density, u-wind, w-wind, and potential temperature at that location
//hr and ht are output background hydrostatic density and potential temperature at that location
void density_current( double x , double z , double *r , double *u , double *w , double *t , double *hr , double *ht ) {
  hydro_const_theta(z,hr,ht);
  *r = 0.;
  *t = 0.;
  *u = 0.;
  *w = 0.;
  *t = (*t) + sample_ellipse_cosine(x,z,-20. ,xlen/2,5000.,4000.,2000.);
}


//x and z are input coordinates at which to sample
//r,u,w,t are output density, u-wind, w-wind, and potential temperature at that location
//hr and ht are output background hydrostatic density and potential temperature at that location
void gravity_waves ( double x , double z , double *r , double *u , double *w , double *t , double *hr , double *ht ) {
  hydro_const_bvfreq(z,0.02,hr,ht);
  *r = 0.;
  *t = 0.;
  *u = 15.;
  *w = 0.;
}


//Rising thermal
//x and z are input coordinates at which to sample
//r,u,w,t are output density, u-wind, w-wind, and potential temperature at that location
//hr and ht are output background hydrostatic density and potential temperature at that location
void thermal( double x , double z , double *r , double *u , double *w , double *t , double *hr , double *ht ) {
  hydro_const_theta(z,hr,ht);
  *r = 0.;
  *t = 0.;
  *u = 0.;
  *w = 0.;
  *t = (*t) + sample_ellipse_cosine(x,z, 3. ,xlen/2,2000.,2000.,2000.);
}


//Colliding thermals
//x and z are input coordinates at which to sample
//r,u,w,t are output density, u-wind, w-wind, and potential temperature at that location
//hr and ht are output background hydrostatic density and potential temperature at that location
void collision( double x , double z , double *r , double *u , double *w , double *t , double *hr , double *ht ) {
  hydro_const_theta(z,hr,ht);
  *r = 0.;
  *t = 0.;
  *u = 0.;
  *w = 0.;
  *t = (*t) + sample_ellipse_cosine(x,z, 20.,xlen/2,2000.,2000.,2000.);
  *t = (*t) + sample_ellipse_cosine(x,z,-20.,xlen/2,8000.,2000.,2000.);
}


//Establish hydrostatic balance using constant potential temperature (thermally neutral atmosphere)
//z is the input coordinate
//r and t are the output background hydrostatic density and potential temperature
void hydro_const_theta( double z , double *r , double *t ) {
  const double theta0 = 300.;  //Background potential temperature
  const double exner0 = 1.;    //Surface-level Exner pressure
  double       p,exner,rt;
  //Establish hydrostatic balance first using Exner pressure
  *t = theta0;                                  //Potential Temperature at z
  exner = exner0 - grav * z / (cp * theta0);   //Exner pressure at z
  p = p0 * pow(exner,(cp/rd));                 //Pressure at z
  rt = pow((p / C0),(1. / gamm));             //rho*theta at z
  *r = rt / (*t);                                  //Density at z
}


//Establish hydrostatic balance using constant Brunt-Vaisala frequency
//z is the input coordinate
//bv_freq0 is the constant Brunt-Vaisala frequency
//r and t are the output background hydrostatic density and potential temperature
void hydro_const_bvfreq( double z , double bv_freq0 , double *r , double *t ) {
  const double theta0 = 300.;  //Background potential temperature
  const double exner0 = 1.;    //Surface-level Exner pressure
  double       p, exner, rt;
  *t = theta0 * exp( bv_freq0*bv_freq0 / grav * z );                                    //Pot temp at z
  exner = exner0 - grav*grav / (cp * bv_freq0*bv_freq0) * ((*t) - theta0) / ((*t) * theta0); //Exner pressure at z
  p = p0 * pow(exner,(cp/rd));                                                         //Pressure at z
  rt = pow((p / C0),(1. / gamm));                                                  //rho*theta at z
  *r = rt / (*t);                                                                          //Density at z
}


//Sample from an ellipse of a specified center, radius, and amplitude at a specified location
//x and z are input coordinates
//amp,x0,z0,xrad,zrad are input amplitude, center, and radius of the ellipse
double sample_ellipse_cosine( double x , double z , double amp , double x0 , double z0 , double xrad , double zrad ) {
  double dist;
  //Compute distance from bubble center
  dist = sqrt( ((x-x0)/xrad)*((x-x0)/xrad) + ((z-z0)/zrad)*((z-z0)/zrad) ) * pi / 2.;
  //If the distance from bubble center is less than the radius, create a cos**2 profile
  if (dist <= pi / 2.) {
    return amp * pow(cos(dist),2.);
  } else {
    return 0.;
  }
}


//Output the fluid state (state) to a NetCDF file at a given elapsed model time (etime)
//The file I/O uses parallel-netcdf, the only external library required for this mini-app.
//If it's too cumbersome, you can comment the I/O out, but you'll miss out on some potentially cool graphics
void output( double *state , double etime ) {
  int ncid, t_dimid, x_dimid, z_dimid, dens_varid, uwnd_varid, wwnd_varid, theta_varid, t_varid, dimids[3];
  int i, k, ind_r, ind_u, ind_w, ind_t;
  MPI_Offset st1[1], ct1[1], st3[3], ct3[3];
  //Temporary arrays to hold density, u-wind, w-wind, and potential temperature (theta)
  double *dens, *uwnd, *wwnd, *theta;
  double *etimearr;
  //Inform the user
  if (mainproc) { printf("*** OUTPUT ***\n"); }
  //Allocate some (big) temp arrays
  dens     = (double *) malloc(nx*nz*sizeof(double));
  uwnd     = (double *) malloc(nx*nz*sizeof(double));
  wwnd     = (double *) malloc(nx*nz*sizeof(double));
  theta    = (double *) malloc(nx*nz*sizeof(double));
  etimearr = (double *) malloc(1    *sizeof(double));

  //If the elapsed time is zero, create the file. Otherwise, open the file
  if (etime == 0) {
  	  //Create the file
    ncwrap( ncmpi_create( MPI_COMM_WORLD , "output.nc" , NC_CLOBBER , MPI_INFO_NULL , &ncid ) , __LINE__ );
    //Create the dimensions
    ncwrap( ncmpi_def_dim( ncid , "t" , (MPI_Offset) NC_UNLIMITED , &t_dimid ) , __LINE__ );
    ncwrap( ncmpi_def_dim( ncid , "x" , (MPI_Offset) nx_glob      , &x_dimid ) , __LINE__ );
    ncwrap( ncmpi_def_dim( ncid , "z" , (MPI_Offset) nz_glob      , &z_dimid ) , __LINE__ );
    //Create the variables
    dimids[0] = t_dimid;
    ncwrap( ncmpi_def_var( ncid , "t"     , NC_DOUBLE , 1 , dimids ,     &t_varid ) , __LINE__ );
    dimids[0] = t_dimid; dimids[1] = z_dimid; dimids[2] = x_dimid;
    ncwrap( ncmpi_def_var( ncid , "dens"  , NC_DOUBLE , 3 , dimids ,  &dens_varid ) , __LINE__ );
    ncwrap( ncmpi_def_var( ncid , "uwnd"  , NC_DOUBLE , 3 , dimids ,  &uwnd_varid ) , __LINE__ );
    ncwrap( ncmpi_def_var( ncid , "wwnd"  , NC_DOUBLE , 3 , dimids ,  &wwnd_varid ) , __LINE__ );
    ncwrap( ncmpi_def_var( ncid , "theta" , NC_DOUBLE , 3 , dimids , &theta_varid ) , __LINE__ );
    //End "define" mode
    ncwrap( ncmpi_enddef( ncid ) , __LINE__ );
  } else {
    //Open the file
    ncwrap( ncmpi_open( MPI_COMM_WORLD , "output.nc" , NC_WRITE , MPI_INFO_NULL , &ncid ) , __LINE__ );
    //Get the variable IDs
    ncwrap( ncmpi_inq_varid( ncid , "dens"  ,  &dens_varid ) , __LINE__ );
    ncwrap( ncmpi_inq_varid( ncid , "uwnd"  ,  &uwnd_varid ) , __LINE__ );
    ncwrap( ncmpi_inq_varid( ncid , "wwnd"  ,  &wwnd_varid ) , __LINE__ );
    ncwrap( ncmpi_inq_varid( ncid , "theta" , &theta_varid ) , __LINE__ );
    ncwrap( ncmpi_inq_varid( ncid , "t"     ,     &t_varid ) , __LINE__ );
  }

  //Store perturbed values in the temp arrays for output
  for (k=0; k<nz; k++) {
    for (i=0; i<nx; i++) {
      ind_r = ID_DENS*(nz+2*hs)*(nx+2*hs) + (k+hs)*(nx+2*hs) + i+hs;
      ind_u = ID_UMOM*(nz+2*hs)*(nx+2*hs) + (k+hs)*(nx+2*hs) + i+hs;
      ind_w = ID_WMOM*(nz+2*hs)*(nx+2*hs) + (k+hs)*(nx+2*hs) + i+hs;
      ind_t = ID_RHOT*(nz+2*hs)*(nx+2*hs) + (k+hs)*(nx+2*hs) + i+hs;
      dens [k*nx+i] = state[ind_r];
      uwnd [k*nx+i] = state[ind_u] / ( hy_dens_cell[k+hs] + state[ind_r] );
      wwnd [k*nx+i] = state[ind_w] / ( hy_dens_cell[k+hs] + state[ind_r] );
      theta[k*nx+i] = ( state[ind_t] + hy_dens_theta_cell[k+hs] ) / ( hy_dens_cell[k+hs] + state[ind_r] ) - hy_dens_theta_cell[k+hs] / hy_dens_cell[k+hs];
    }
  }

  //Write the grid data to file with all the processes writing collectively
  st3[0] = num_out; st3[1] = k_beg; st3[2] = i_beg;
  ct3[0] = 1      ; ct3[1] = nz   ; ct3[2] = nx   ;
  ncwrap( ncmpi_put_vara_double_all( ncid ,  dens_varid , st3 , ct3 , dens  ) , __LINE__ );
  ncwrap( ncmpi_put_vara_double_all( ncid ,  uwnd_varid , st3 , ct3 , uwnd  ) , __LINE__ );
  ncwrap( ncmpi_put_vara_double_all( ncid ,  wwnd_varid , st3 , ct3 , wwnd  ) , __LINE__ );
  ncwrap( ncmpi_put_vara_double_all( ncid , theta_varid , st3 , ct3 , theta ) , __LINE__ );

  //Only the main process needs to write the elapsed time
  //Begin "independent" write mode
  ncwrap( ncmpi_begin_indep_data(ncid) , __LINE__ );
  //write elapsed time to file
  if (mainproc) {
    st1[0] = num_out;
    ct1[0] = 1;
    etimearr[0] = etime; ncwrap( ncmpi_put_vara_double( ncid , t_varid , st1 , ct1 , etimearr ) , __LINE__ );
  }
  //End "independent" write mode
  ncwrap( ncmpi_end_indep_data(ncid) , __LINE__ );

  //Close the file
  ncwrap( ncmpi_close(ncid) , __LINE__ );

  //Increment the number of outputs
  num_out = num_out + 1;

  //Deallocate the temp arrays
  free( dens     );
  free( uwnd     );
  free( wwnd     );
  free( theta    );
  free( etimearr );
}


//Error reporting routine for the PNetCDF I/O
void ncwrap( int ierr , int line ) {
  if (ierr != NC_NOERR) {
    printf("NetCDF Error at line: %d\n", line);
    printf("%s\n",ncmpi_strerror(ierr));
    exit(-1);
  }
}


void finalize() {
  int ierr;
  free( mass  );
  free( mass0 );
  free( te    );
  free( te0   );
  free( state );
  free( state_tmp );
  free( flux );
  free( tend );
  free( hy_dens_cell );
  free( hy_dens_theta_cell );
  free( hy_dens_int );
  free( hy_dens_theta_int );
  free( hy_pressure_int );

  free( stateh );
  free( state_tmph );
  free( fluxh );
  free( tendh );
  free( hy_dens_cellh );
  free( hy_dens_theta_cellh );
  free( hy_dens_inth );
  free( hy_dens_theta_inth );
  free( hy_pressure_inth );

  free( statedl );
  free( state_tmpdl );
  free( fluxdl );
  free( tenddl );
  free( hy_dens_celldl );
  free( hy_dens_theta_celldl );
  free( hy_dens_intdl );
  free( hy_dens_theta_intdl );
  free( hy_pressure_intdl );

  free( statedr );
  free( state_tmpdr );
  free( fluxdr );
  free( tenddr );
  free( hy_dens_celldr );
  free( hy_dens_theta_celldr );
  free( hy_dens_intdr );
  free( hy_dens_theta_intdr );
  free( hy_pressure_intdr );



  free( sendbuf_l );
  free( sendbuf_r );
  free( recvbuf_l );
  free( recvbuf_r );
  free( sendbuf_local );
  free( recvbuf_local );
  ierr = MPI_Finalize();
}


//Compute reduced quantities for error checking without resorting to the "ncdiff" tool
void reductions( double *mass , double *te ) {
  double mass_ = 0;
  double te_   = 0;
  for (int k=0; k<nz; k++) {
    for (int i=0; i<nx; i++) {
      int ind_r = ID_DENS*(nz+2*hs)*(nx+2*hs) + (k+hs)*(nx+2*hs) + i+hs;
      int ind_u = ID_UMOM*(nz+2*hs)*(nx+2*hs) + (k+hs)*(nx+2*hs) + i+hs;
      int ind_w = ID_WMOM*(nz+2*hs)*(nx+2*hs) + (k+hs)*(nx+2*hs) + i+hs;
      int ind_t = ID_RHOT*(nz+2*hs)*(nx+2*hs) + (k+hs)*(nx+2*hs) + i+hs;
      double r  =   state[ind_r] + hy_dens_cell[hs+k];             // Density
      double u  =   state[ind_u] / r;                              // U-wind
      double w  =   state[ind_w] / r;                              // W-wind
      double th = ( state[ind_t] + hy_dens_theta_cell[hs+k] ) / r; // Potential Temperature (theta)
      double p  = C0*pow(r*th,gamm);                               // Pressure
      double t  = th / pow(p0/p,rd/cp);                            // Temperature
      double ke = r*(u*u+w*w);                                     // Kinetic Energy
      double ie = r*cv*t;                                          // Internal Energy
      mass_ += r        *dx*dz; // Accumulate domain mass
      te_   += (ke + ie)*dx*dz; // Accumulate domain total energy
    }
  }
  double glob[2], loc[2];
  loc[0] = mass_;
  loc[1] = te_;
  int ierr = MPI_Allreduce(loc,glob,2,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
  mass_ = glob[0];
  te_   = glob[1];
  *mass = mass_;
  *te   = te_;
}


