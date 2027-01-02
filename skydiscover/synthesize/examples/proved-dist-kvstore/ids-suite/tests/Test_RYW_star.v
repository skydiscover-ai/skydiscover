(* Tests for I_RYW_star: the general guarantee of the get-guard, and normal
   reads run through the spec's own operations. *)

From Coq Require Import List Bool Arith PeanoNat.
Require Import KVS.KVStore KVS.I_RYW_star.
Import ListNotations I_RYW_star.

(* Resolve the key/client comparisons that appear after unfolding. *)
Ltac crunch :=
  repeat (simpl; match goal with
  | |- context[Nat.eq_dec ?x ?x] => destruct (Nat.eq_dec x x) as [_|?]; [|contradiction]
  | |- context[Nat.eqb ?x ?x] => rewrite Nat.eqb_refl
  | H : ?a <> ?b |- context[Nat.eq_dec ?a ?b] => destruct (Nat.eq_dec a b); [contradiction|]
  | H : ?a <> ?b |- context[Nat.eq_dec ?b ?a] => destruct (Nat.eq_dec b a); [congruence|]
  | H : ?a <> ?b |- context[Nat.eqb ?a ?b] => rewrite (proj2 (Nat.eqb_neq a b) H)
  | H : ?a <> ?b |- context[Nat.eqb ?b ?a] => rewrite (proj2 (Nat.eqb_neq b a) (not_eq_sym H))
  end).

(* The state replica r reaches after applying one put by client w on key k,
   issued from w's initial session. *)
Definition after_put (w : ClientId) (r : ReplicaId) (k : Key) (v0 v : Val) : RState :=
  put k v (fst (putReq k v w (cInit w))) w r (rInit r v0).

(* c's get payload for k after c issued put(k, v1). *)
Definition payload_after_own_put (c : ClientId) (k : Key) (v1 : Val) : GetReqPayload :=
  fst (getReq k c (snd (putReq k v1 c (cInit c)))).

Lemma payload_after_own_put_eq : forall c k v1, payload_after_own_put c k v1 = [1].
Proof.
  intros. unfold payload_after_own_put, getReq, putReq, cInit, p_at_k. simpl.
  rewrite Nat.eqb_refl. reflexivity.
Qed.

(* Normal case: once c's put is applied at r, c's read passes and returns v1. *)
Lemma read_after_own_put_allowed :
  forall c r k v0 v1,
    getGuard k (payload_after_own_put c k v1) c r (after_put c r k v0 v1) = true
    /\ fst (fst (get k (payload_after_own_put c k v1) c r (after_put c r k v0 v1))) = v1.
Proof.
  intros. rewrite payload_after_own_put_eq.
  unfold getGuard, get, after_put, put, putReq, cInit, rInit, p_at_k, applied_by.
  crunch. split; reflexivity.
Qed.

(* Normal case: c's put is applied, then another client w overwrites k at r.
   c's read passes and returns w's later value. *)
Lemma read_after_later_overwrite_allowed :
  forall c w r k v0 v1 v2,
    c <> w ->
    let s1 := after_put c r k v0 v1 in
    let s2 := put k v2 (fst (putReq k v2 w (cInit w))) w r s1 in
    getGuard k (payload_after_own_put c k v1) c r s2 = true
    /\ fst (fst (get k (payload_after_own_put c k v1) c r s2)) = v2.
Proof.
  intros c w r k v0 v1 v2 Hcw. rewrite payload_after_own_put_eq.
  unfold getGuard, get, after_put, put, putReq, cInit, rInit, p_at_k, applied_by.
  crunch. split; reflexivity.
Qed.

(* General guarantee: if the guard passes, every past put of c on k that is in
   the payload has been applied to k at this replica. *)
Lemma getGuard_true_own_puts_applied :
  forall k p c r s,
    getGuard k p c r s = true ->
    forall t, In t p -> In (c, t) (snd (s k)).
Proof.
  intros k p c r s H t Ht. unfold getGuard in H.
  destruct (s k) as [[[[v c'] t'] p'] A]. simpl.
  apply andb_true_iff in H. destruct H as [H _].
  unfold list_subset in H. rewrite forallb_forall in H.
  specialize (H t Ht). apply existsb_exists in H. destruct H as [x [Hx Heq]].
  apply Nat.eqb_eq in Heq. subst x.
  unfold applied_by in Hx. apply in_map_iff in Hx. destruct Hx as [[c1 t1] [Hs Hin]].
  simpl in Hs. subst t1. apply filter_In in Hin. destruct Hin as [Hin Hc].
  simpl in Hc. apply Nat.eqb_eq in Hc. subst c1. exact Hin.
Qed.
