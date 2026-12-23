/*
 * Optional per-attempt trajectory instrumentation for RASPA2.
 *
 * Enable with RASPA_MOVE_TRACE=1. RASPA_MOVE_TRACE_MAX_ATTEMPTS limits the
 * number of production attempts written. This code records the post-attempt
 * state for every trial and records changed states in a second trajectory.
 */
static int MoveTraceEnabled=0;
static int MoveTracePending=0;
static long long MoveTraceMaxAttempts=0;
static long long MoveTraceAttempts=0;
static long long MoveTraceAccepted=0;
static int MoveTraceSystem=0;
static int MoveTraceCountBefore=0;
static unsigned long long MoveTraceHashBefore=0;
static FILE *MoveTraceAttemptFile=NULL;
static FILE *MoveTraceAcceptedFile=NULL;
static FILE *MoveTraceMetadataFile=NULL;

static unsigned long long MoveTraceHashBytes(unsigned long long hash,const void *value,size_t size)
{
  const unsigned char *bytes;
  size_t i;

  bytes=(const unsigned char*)value;
  for(i=0;i<size;i++)
  {
    hash^=(unsigned long long)bytes[i];
    hash*=1099511628211ULL;
  }
  return hash;
}

static unsigned long long MoveTraceHashSystem(int system)
{
  int i,j;
  unsigned long long hash;
  VECTOR position;

  hash=1469598103934665603ULL;
  hash=MoveTraceHashBytes(hash,&NumberOfAdsorbateMolecules[system],sizeof(int));
  for(i=0;i<NumberOfAdsorbateMolecules[system];i++)
  {
    hash=MoveTraceHashBytes(hash,&Adsorbates[system][i].Type,sizeof(int));
    for(j=0;j<Adsorbates[system][i].NumberOfAtoms;j++)
    {
      position=Adsorbates[system][i].Atoms[j].Position;
      hash=MoveTraceHashBytes(hash,&position.x,sizeof(REAL));
      hash=MoveTraceHashBytes(hash,&position.y,sizeof(REAL));
      hash=MoveTraceHashBytes(hash,&position.z,sizeof(REAL));
    }
  }
  return hash;
}

static void MoveTraceWritePDB(FILE *file,int system,long long model)
{
  int i,j,serial,type;
  VECTOR position;

  fprintf(file,"MODEL     %lld\n",model);
  serial=1;
  for(i=0;i<NumberOfAdsorbateMolecules[system];i++)
  {
    for(j=0;j<Adsorbates[system][i].NumberOfAtoms;j++)
    {
      type=Adsorbates[system][i].Atoms[j].Type;
      if(PseudoAtoms[type].PrintToPDB)
      {
        position=Adsorbates[system][i].Atoms[j].Position;
        fprintf(file,
          "ATOM  %5d  %-3s MOL          %8.3lf%8.3lf%8.3lf  1.00  0.00          %-2s\n",
          serial++,
          PseudoAtoms[type].PrintToPDBName,
          (double)position.x,
          (double)position.y,
          (double)position.z,
          PseudoAtoms[type].ChemicalElement);
      }
    }
  }
  fprintf(file,"ENDMDL\n");
}

static void MoveTraceInitialize(void)
{
  const char *enabled;
  const char *limit;

  enabled=getenv("RASPA_MOVE_TRACE");
  if(enabled==NULL||enabled[0]=='\0'||strcmp(enabled,"0")==0) return;
  if(MoveTraceAttempts>0) return;

  limit=getenv("RASPA_MOVE_TRACE_MAX_ATTEMPTS");
  MoveTraceMaxAttempts=limit==NULL?0:strtoll(limit,NULL,10);
  MoveTraceAttemptFile=fopen("MoveTrajectory_attempts.pdb","w");
  MoveTraceAcceptedFile=fopen("MoveTrajectory_accepted.pdb","w");
  MoveTraceMetadataFile=fopen("MoveTrajectory_attempts.csv","w");
  if(MoveTraceAttemptFile==NULL||MoveTraceAcceptedFile==NULL||
     MoveTraceMetadataFile==NULL)
  {
    fprintf(stderr,"Failed to open move-trajectory output files\n");
    exit(EXIT_FAILURE);
  }
  fprintf(MoveTraceMetadataFile,
    "attempt,cycle,step,accepted,accepted_index,n_before,n_after\n");
  MoveTraceEnabled=1;
}

static void MoveTraceBeforeAttempt(long long cycle,int step)
{
  (void)cycle;
  (void)step;
  MoveTracePending=0;
  if(!MoveTraceEnabled) return;
  if(MoveTraceMaxAttempts>0&&MoveTraceAttempts>=MoveTraceMaxAttempts) return;
  MoveTraceSystem=CurrentSystem;
  MoveTraceCountBefore=NumberOfAdsorbateMolecules[MoveTraceSystem];
  MoveTraceHashBefore=MoveTraceHashSystem(MoveTraceSystem);
  MoveTracePending=1;
}

static void MoveTraceAfterAttempt(long long cycle,int step)
{
  int accepted;
  int count_after;
  unsigned long long hash_after;
  long long accepted_index;

  if(!MoveTracePending) return;
  count_after=NumberOfAdsorbateMolecules[MoveTraceSystem];
  hash_after=MoveTraceHashSystem(MoveTraceSystem);
  accepted=(hash_after!=MoveTraceHashBefore);
  MoveTraceAttempts++;
  MoveTraceWritePDB(
    MoveTraceAttemptFile,MoveTraceSystem,MoveTraceAttempts);
  accepted_index=-1;
  if(accepted)
  {
    MoveTraceAccepted++;
    accepted_index=MoveTraceAccepted;
    MoveTraceWritePDB(
      MoveTraceAcceptedFile,MoveTraceSystem,MoveTraceAccepted);
  }
  fprintf(MoveTraceMetadataFile,"%lld,%lld,%d,%d,%lld,%d,%d\n",
    MoveTraceAttempts,cycle,step,accepted,accepted_index,
    MoveTraceCountBefore,count_after);
  MoveTracePending=0;
}

static void MoveTraceFinalize(void)
{
  if(!MoveTraceEnabled) return;
  fclose(MoveTraceAttemptFile);
  fclose(MoveTraceAcceptedFile);
  fclose(MoveTraceMetadataFile);
  MoveTraceAttemptFile=NULL;
  MoveTraceAcceptedFile=NULL;
  MoveTraceMetadataFile=NULL;
  fprintf(stdout,
    "Move trajectory: %lld attempts, %lld changed states\n",
    MoveTraceAttempts,MoveTraceAccepted);
  MoveTraceEnabled=0;
}
