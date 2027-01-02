(* I_MR_star.v — Monotonic Reads Specification (starred = abstract).

   This is the abstract MR spec. The session tracks two sets:
     * past puts the session has done (Set[T x K])
     * dependencies acquired from previous gets (Set[C x T x K])
   The replica records, per key, the stored value with its origin and
   earlier puts, and the set A of puts applied to that key. The read-guard
   requires that the read does not go backwards relative to a previous read
   (see "Read guard" below).

   ===== Translation table (paper notation -> Coq) =====
   Paper                                                Coq
   ----------------------------------------------------------------------
   T := Nat                                             Timestamp (= nat)
   CState := Set[T x K] x Set[C x T x K]                pair of lists
   cInit(c) := <empty, empty>                           ([], [])
   RState := K |-> (V x C x T x Set[T x K] x Set[C x T])  5-tuple-valued map
   rInit(r, v0) := [k |-> <v0, c0, 0, empty, {<c0, 0>}>]  constant function
   GetReqPayload := Set[C x T]                          list (ClientId * Timestamp)
   GetResPayload := C x T                               (ClientId * Timestamp)
   PutReqPayload := T x Set[T x K]                      (Timestamp * list (Timestamp * Key))

   Helpers:
     d|k for d : Set[C x T x K]   = { <c,t> | <c,t,k> in d }
     d|k for d : Set[T x K]       = { t     | <t,k>   in d }
     d|c for d : Set[C x T]       = { t     | <c,t>   in d }

   getReq (k)(_, <p, d>) := ret <d|k, <p, d>>
   getGuard (k)(d)(c, _, sigma) :=
       let <_, c', t', d', A> <- sigma(k) in
       d subset A  /\  d|c' subset d'|k union {t'}
   get (k)(_)(_, _, sigma) :=
       let <v, c, t, _, _> <- sigma(k) in
       ret <v, <c, t>, sigma>
   getRes (k, _)(<c, t>)(_, <p, d>) := <p, d union {<c, t, k>}>
   putReq (k, _)(_, <p, d>) :=
       let t := |p| + 1, p' := p union {<t, k>} in
       ret <<t, p>, <p', d>>
   putGuard always true
   put (k, v)(<t, p>)(c, _, sigma) :=
       let <_, _, _, _, A> <- sigma(k) in
       sigma[k |-> <v, c, t, p, A union {<c, t>}>]

   ===== Read guard =====
   A holds the puts applied to k at this replica, starting with the initial
   write <c0, 0>. Replicas may apply puts in any order, so a read of k with
   session dependencies d (the writes on k the client has already observed)
   is served only when both hold:
     (1) the replica has applied every write in d          (d subset A);
     (2) the stored value is not older than the writes in d by the same
         writer c'                              (d|c' subset d'|k union {t'}). *)

From Coq Require Import List Bool Arith PeanoNat.
Require Import KVS.KVStore.
Export ListNotations.

Module I_MR_star <: AlgDef.

  (* ===== Data types ===== *)

  (* CState first slot: session puts (Set[T x K]).
     CState second slot: session dependencies (Set[C x T x K]). *)
  Definition SessionPuts : Type := list (Timestamp * Key).
  Definition SessionDeps : Type := list (ClientId * Timestamp * Key).

  Definition CState : Type := (SessionPuts * SessionDeps)%type.

  (* RState entry: <V, C, T, Set[T x K], Set[C x T]>. The last slot is the
     set A of puts applied to this key. *)
  Definition REntry : Type :=
    (Val * ClientId * Timestamp * list (Timestamp * Key) * list (ClientId * Timestamp))%type.
  Definition RState : Type := Key -> REntry.

  (* cInit(c) := <empty, empty> *)
  Definition cInit (c : ClientId) : CState := ([], []).

  (* rInit(r, v0) := [k |-> <v0, c0, 0, empty, {<c0, 0>}>] *)
  Definition rInit (r : ReplicaId) (v0 : Val) : RState :=
    fun _k : Key => (v0, c0, 0, @nil (Timestamp * Key), [(c0, 0)]).

  Definition GetReqPayload : Type := list (ClientId * Timestamp).
  Definition GetResPayload : Type := (ClientId * Timestamp)%type.
  Definition PutReqPayload : Type := (Timestamp * list (Timestamp * Key))%type.

  (* ===== Decidable equality on payloads ===== *)

  Definition ct_eq_dec : forall (x y : ClientId * Timestamp), {x = y} + {x <> y}.
  Proof. decide equality; apply Nat.eq_dec. Defined.

  Definition tk_eq_dec : forall (x y : Timestamp * Key), {x = y} + {x <> y}.
  Proof. decide equality; apply Nat.eq_dec. Defined.

  Definition GetReqPayload_eq_dec : forall (x y : GetReqPayload), {x = y} + {x <> y}.
  Proof. apply list_eq_dec. apply ct_eq_dec. Defined.

  Definition GetResPayload_eq_dec : forall (x y : GetResPayload), {x = y} + {x <> y}.
  Proof. apply ct_eq_dec. Defined.

  Definition PutReqPayload_eq_dec : forall (x y : PutReqPayload), {x = y} + {x <> y}.
  Proof.
    intros [t1 p1] [t2 p2].
    destruct (Nat.eq_dec t1 t2);
      [destruct (list_eq_dec tk_eq_dec p1 p2) |];
      try (left; congruence); right; congruence.
  Defined.

  (* ===== Helpers from the figure (three overloads of `|`) ===== *)

  (* d|k for d : Set[C x T x K]  =  { <c,t> | <c,t,k> in d } *)
  Definition proj_ctk_to_ct (d : SessionDeps) (k : Key)
      : list (ClientId * Timestamp) :=
    map (fun e : ClientId * Timestamp * Key => fst e)
        (filter (fun e : ClientId * Timestamp * Key => Nat.eqb (snd e) k) d).

  (* d|k for d : Set[T x K]  =  { t | <t,k> in d } *)
  Definition proj_tk_to_t (d : list (Timestamp * Key)) (k : Key)
      : list Timestamp :=
    map fst (filter (fun e : Timestamp * Key => Nat.eqb (snd e) k) d).

  (* d|c for d : Set[C x T]  =  { t | <c,t> in d } *)
  Definition proj_ct_to_t (d : list (ClientId * Timestamp)) (c : ClientId)
      : list Timestamp :=
    map snd (filter (fun e : ClientId * Timestamp => Nat.eqb (fst e) c) d).

  (* d subset A over list (ClientId * Timestamp). *)
  Definition ct_subset (d A : list (ClientId * Timestamp)) : bool :=
    forallb (fun e : ClientId * Timestamp =>
               existsb (fun a : ClientId * Timestamp =>
                          Nat.eqb (fst a) (fst e) && Nat.eqb (snd a) (snd e)) A) d.

  (* Subset check over list Timestamp. *)
  Definition list_subset (p q : list Timestamp) : bool :=
    forallb (fun x => existsb (Nat.eqb x) q) p.

  (* ===== Operations ===== *)

  (*
       getReq (k)(_, <p, d>) := ret <d|k, <p, d>> *)
  Definition getReq (k : Key) (c : ClientId) (sigma : CState)
      : (GetReqPayload * CState) :=
    let '(p, d) := sigma in
    (proj_ctk_to_ct d k, sigma).

  (* getGuard (k)(d)(c, _, sigma) :=
       let <_, c', t', d', A> <- sigma(k) in
       d subset A  /\  d|c' subset d'|k union {t'}
     (1) the replica has applied every write the session observed on k;
     (2) the stored value is not older than those writes by its writer. *)
  Definition getGuard (k : Key) (d : GetReqPayload) (c : ClientId) (r : ReplicaId)
      (s : RState) : bool :=
    let '(_, c', t', d', A) := s k in
    ct_subset d A
    && list_subset (proj_ct_to_t d c') (t' :: proj_tk_to_t d' k).

  (*
       get (k)(_)(_, _, sigma) :=
         let <v, c, t, _, _> <- sigma(k) in
         ret <v, <c, t>, sigma> *)
  Definition get (k : Key) (p : GetReqPayload) (c : ClientId) (r : ReplicaId)
      (s : RState) : (Val * GetResPayload * RState) :=
    let '(v, c_origin, t, _, _) := s k in
    (v, (c_origin, t), s).

  (*
       getRes (k, _)(<c, t>)(_, <p, d>) := <p, d union {<c, t, k>}>
     (Adds the returned origin to the session deps under the read key.) *)
  Definition getRes (k : Key) (v : Val) (resp : GetResPayload) (c : ClientId)
      (sigma : CState) : CState :=
    let '(c_origin, t) := resp in
    let '(p, d) := sigma in
    (p, (c_origin, t, k) :: d).

  (*
       putReq (k, _)(_, <p, d>) :=
         let t := |p| + 1
         let p' := p union {<t, k>}
         ret <<t, p>, <p', d>>
     IMPORTANT: payload's second slot is the OLD `p` (not p'). *)
  Definition putReq (k : Key) (v : Val) (c : ClientId) (sigma : CState)
      : (PutReqPayload * CState) :=
    let '(p, d) := sigma in
    let t := length p + 1 in
    let p' := (t, k) :: p in
    ((t, p), (p', d)).

  (* putGuard always true. *)
  Definition putGuard (k : Key) (v : Val) (p : PutReqPayload) (c : ClientId)
      (r : ReplicaId) (s : RState) : bool :=
    true.

  (*
       put (k, v)(<t, p>)(c, _, sigma) :=
         let <_, _, _, _, A> <- sigma(k) in
         sigma[k |-> <v, c, t, p, A union {<c, t>}>] *)
  Definition put (k : Key) (v : Val) (p : PutReqPayload) (c : ClientId)
      (r : ReplicaId) (s : RState) : RState :=
    let '(t, past) := p in
    let '(_, _, _, _, A) := s k in
    fun k' : Key => if Nat.eq_dec k k' then (v, c, t, past, (c, t) :: A) else s k'.

End I_MR_star.
