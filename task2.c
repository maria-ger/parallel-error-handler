#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <signal.h>
#include <mpi.h>
#include <mpi-ext.h>

#define N (2*2*2*2*2*2+2)
#define Max(a,b) ((a)>(b)?(a):(b))
#define ERROR_IT 42
#define CHECK_IT 10
#define F 5
int error_ranks[F] = {4, 5, 7, 8, 10};

double eps, e, maxeps = 0.1e-7;
int it, itmax = 100;
int i,j;
double (*A)[N], (*B)[N], (*buf)[N];

int tag, nrows, startrow, start, last;

void relax();
void resid();
void init();
void verify();  

MPI_Comm comm;
MPI_Errhandler errh;
MPI_File fh;
int last_check_it;
int handled;
void set_view();
int save_checkpoint();
void test_to_const();
void load_checkpoint();

int failed(int rank);

void error_handler(MPI_Comm* pcomm, int* perr, ...) {
	int rank, numtasks, len, num_fails, err = *perr, eclass;
	MPI_Error_class(err, &eclass);
    if(MPIX_ERR_PROC_FAILED != eclass && MPIX_ERR_REVOKED != eclass) {
        MPI_Abort(*pcomm, err);
    }
	MPIX_Comm_revoke(*pcomm);
	MPIX_Comm_shrink(*pcomm, &comm);
	MPI_Comm_set_errhandler(comm, errh);
    MPI_Comm_size(comm, &numtasks);
	MPI_Comm_rank(comm, &rank);
	nrows = N / numtasks;
	startrow = rank * nrows;
	if (rank == numtasks - 1) nrows += N % numtasks;
	start = 0; 
	last = nrows - 1;
    if (rank == 0) start += 1;
    else if (rank == numtasks - 1) last -= 1;
	handled = 1;
	free(A);
	free(B);
	load_checkpoint();
	it = last_check_it + 1;
}

int main(int argc, char **argv)
{
	int rank, numtasks;
	comm = MPI_COMM_WORLD;
    MPI_Init(&argc, &argv);
	MPI_Comm_size(comm, &numtasks);
	MPI_Comm_rank(comm, &rank);
	MPI_Comm_create_errhandler(error_handler, &errh);
	MPI_Comm_set_errhandler(comm, errh);
    nrows = N / numtasks;
	startrow = rank * nrows;
	if (rank == numtasks - 1) nrows += N % numtasks;
	A = malloc(nrows * N * sizeof(double));
	B = malloc(nrows * N * sizeof(double));
	init();
    buf = malloc(2 * N * sizeof(double));
    start = 0; 
	last = nrows - 1;
    if (rank == 0) start += 1;
    else if (rank == numtasks - 1) last -= 1;
	for(it = 1; it <= itmax; it++)
	{
		if (!handled && it == ERROR_IT) {
			if (failed(rank)) {
				raise(SIGKILL);
			}
			MPI_Barrier(comm);
		}
		eps = 0.;
		relax();
		resid();
		if (rank == 0) printf( "it=%4i   eps=%f\n", it, e);
		if (it % CHECK_IT == 0) {
			int ready = 0, all_ready;
			MPI_File_open(comm, "test", MPI_MODE_CREATE|MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
			set_view();
			if (rank == 0) {
				ready = save_checkpoint();
			}
			MPI_Bcast(&ready, 1, MPI_INT, 0, comm);
			if (ready && rank != 0) {
				ready = save_checkpoint();
			}
			MPI_Allreduce(&ready, &all_ready, 1, MPI_INT, MPI_PROD, comm);
			MPI_File_close(&fh);
			if (all_ready) {
				test_to_const();
				last_check_it = it;
			}
		}

		if (e < maxeps) break;
	}
	verify();
	free(A);
	free(B);
	free(buf);
    MPI_Finalize();
	return 0;
}

void init()
{
	int rank, numtasks;
	MPI_Comm_size(comm, &numtasks);
	MPI_Comm_rank(comm, &rank);
	for (i = 0; i < nrows; i++) {
			A[i][0] = 0;
			for (j = 1; j < N - 1; j++) {
				if ((rank == 0 && i == 0) || (rank == numtasks - 1 && i == nrows - 1)) {
					A[i][j] = 0.;
				} 
				else A[i][j] = ( 1. + startrow + i + j ) ;
			}
			A[i][N-1] = 0;
		}
} 

void relax()
{
	MPI_Status status[4];
	MPI_Request request[4];
	int rank, numtasks;
	MPI_Comm_size(comm, &numtasks);
	MPI_Comm_rank(comm, &rank);
	if (rank != 0) {
		MPI_Irecv(&buf[0][0], N, MPI_DOUBLE, rank - 1, tag, comm, &request[0]);
		MPI_Isend(&A[start][0], N, MPI_DOUBLE, rank - 1, tag, comm, &request[1]);
	}
	if (rank != numtasks - 1) {
		MPI_Irecv(&buf[1][0], N, MPI_DOUBLE, rank + 1, tag, comm, &request[2]);
		MPI_Isend(&A[last][0], N, MPI_DOUBLE, rank + 1, tag, comm, &request[3]);
	}
	for (i = start; i <= last; i++) {
    	for (j = 1; j <= N - 2; j++) {
            B[i][j] = A[i][j-1] + A[i][j+1];
            if (i > start && i < last) {
				B[i][j] += A[i-1][j] + A[i+1][j];
                B[i][j] /= 4.;
			} else if (i == start && i < nrows - 1) B[i][j] += A[i+1][j];
			else if (i == last && i >= 1) B[i][j] += A[i-1][j];
        }
    }
    if (rank == 0) MPI_Waitall(2, &request[2], &status[0]);
	else if (rank == numtasks - 1) MPI_Waitall(2, &request[0], &status[0]);
	else MPI_Waitall(4, &request[0], &status[0]);
	for (j = 1; j <= N - 2; j++) {
		if (rank != 0) B[start][j] += buf[0][j];
		if (rank != numtasks - 1) B[last][j] += buf[1][j];
		B[start][j] /= 4.;
		if (start != last) B[last][j] /= 4.;
    }	
}

void resid()
{
	for(i = start; i <= last; i++)
	for(j = 1; j <= N - 2; j++)
	{
		e = fabs(A[i][j] - B[i][j]);         
		A[i][j] = B[i][j]; 
		eps = Max(eps,e);
	}
	MPI_Allreduce(&eps, &e, 1, MPI_DOUBLE, MPI_MAX, comm);
}

void verify()
{
	int rank;
	MPI_Comm_rank(comm, &rank);
	double s = 0., sum;
	for(i = 0; i <= nrows - 1; i++)
	for(j = 0; j <= N - 1; j++)
	{
		s += A[i][j] * (startrow + i + 1) * (j + 1) / (N * N);
	}
	MPI_Reduce(&s, &sum, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
	if (rank == 0) printf("  S = %f\n", sum);
	MPI_Barrier(comm);
}

int save_checkpoint()
{
	int error = MPI_File_write(fh, A, nrows * N, MPI_DOUBLE, MPI_STATUS_IGNORE);
	if (error != MPI_SUCCESS) return 0;
	return 1;
}

void test_to_const()
{
	MPI_File_open(comm, "test", MPI_MODE_CREATE|MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
	set_view();
	MPI_File_read(fh, A, nrows * N, MPI_DOUBLE, MPI_STATUS_IGNORE);
	MPI_File_close(&fh);
	MPI_File_open(comm, "saved", MPI_MODE_CREATE|MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
	set_view();
	MPI_File_write(fh, A, nrows * N, MPI_DOUBLE, MPI_STATUS_IGNORE);
	MPI_File_close(&fh);
}

void load_checkpoint()
{
	A = malloc(nrows * N * sizeof(double));
	B = malloc(nrows * N * sizeof(double));
	MPI_File_open(comm, "saved", MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
	set_view();
	MPI_File_read(fh, A, nrows * N, MPI_DOUBLE, MPI_STATUS_IGNORE);
	MPI_File_close(&fh);
}

void set_view()
{
	MPI_Datatype etype = MPI_DOUBLE, filetype;
	MPI_Offset disp = 0;
	int sizes[2], subsizes[2], starts[2];
	sizes[0] = N;
	sizes[1] = N;
	subsizes[0] = nrows;
	subsizes[1] = N;
	starts[0] = startrow;
	starts[1] = 0;
	MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, etype, &filetype);
	MPI_Type_commit(&filetype);
	MPI_File_set_view(fh, disp, etype, filetype, "native", MPI_INFO_NULL);
}

int failed(int rank) 
{
	int ind;
	for (ind = 0; ind < F; ind++) {
		if (error_ranks[ind] == rank) return 1;
	}
	return 0;
}
