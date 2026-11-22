use crate::mempool::{
    Mempool,
    errors::{MempoolConflict, RuleError, RuleResult},
    model::tx::{DoubleSpend, MempoolTransaction, TxRemovalReason},
    tx::RbfPolicy,
};
use kaspa_consensus_core::{
    mass::{ContextualMasses, Mass},
    tx::{MutableTransaction, Transaction},
};
use std::sync::Arc;

impl Mempool {
    /// Returns the mempool conflict that sets the replace by fee (RBF) feerate threshold.
    ///
    /// Fails if the transaction does not meet some condition of the RBF policy, excluding the fee/mass condition.
    ///
    /// See [`RbfPolicy`] variants for details of each policy process and success conditions.
    pub(super) fn get_replace_by_fee_constraint(
        &self,
        transaction: &MutableTransaction,
        rbf_policy: RbfPolicy,
    ) -> RuleResult<Option<MempoolConflict>> {
        match rbf_policy {
            RbfPolicy::Forbidden => {
                // When RBF is forbidden, fails early on any double spend
                self.transaction_pool.check_double_spends(transaction)?;
                Ok(None)
            }

            RbfPolicy::Allowed => {
                // When RBF is allowed, never fails since both insertion and replacement are possible
                let double_spends = self.transaction_pool.get_double_spend_transaction_ids(transaction);
                let mut constraint = None;
                for double_spend in double_spends {
                    let conflict = self.get_double_spend_conflict(&double_spend)?;
                    if constraint.is_none_or(|current: MempoolConflict| conflict.feerate() > current.feerate()) {
                        constraint = Some(conflict);
                    }
                }
                Ok(constraint)
            }

            RbfPolicy::Mandatory => {
                // When RBF is mandatory, fails early if we do not have exactly one double spending transaction
                let double_spends = self.transaction_pool.get_double_spend_transaction_ids(transaction);
                match double_spends.len() {
                    0 => Err(RuleError::RejectRbfNoDoubleSpend),
                    1 => self.get_double_spend_conflict(&double_spends[0]).map(Some),
                    _ => Err(RuleError::RejectRbfTooManyDoubleSpendingTransactions),
                }
            }
        }
    }

    /// Validates the same RBF policy constraints as [`Self::get_replace_by_fee_constraint`],
    /// but skips computing the feerate threshold for callers that do not need it.
    pub(super) fn validate_replace_by_fee_policy_constraints(
        &self,
        transaction: &MutableTransaction,
        rbf_policy: RbfPolicy,
    ) -> RuleResult<()> {
        match rbf_policy {
            RbfPolicy::Forbidden => self.transaction_pool.check_double_spends(transaction),
            RbfPolicy::Allowed => Ok(()),
            RbfPolicy::Mandatory => match self.transaction_pool.get_double_spend_transaction_ids(transaction).len() {
                0 => Err(RuleError::RejectRbfNoDoubleSpend),
                1 => Ok(()),
                _ => Err(RuleError::RejectRbfTooManyDoubleSpendingTransactions),
            },
        }
    }

    /// Executes replace by fee (RBF) for an incoming transaction and a policy.
    ///
    /// See [`RbfPolicy`] variants for details of each policy process and success conditions.
    ///
    /// On success, `transaction` is guaranteed to embed no double spend with the mempool.
    ///
    /// On success with the [`RbfPolicy::Mandatory`] policy, some removed transaction is always returned.
    pub(super) fn execute_replace_by_fee(
        &mut self,
        transaction: &MutableTransaction,
        rbf_policy: RbfPolicy,
    ) -> RuleResult<Option<Arc<Transaction>>> {
        match rbf_policy {
            RbfPolicy::Forbidden => {
                self.transaction_pool.check_double_spends(transaction)?;
                Ok(None)
            }

            RbfPolicy::Allowed => {
                let double_spends = self.transaction_pool.get_double_spend_transaction_ids(transaction);
                match double_spends.is_empty() {
                    true => Ok(None),
                    false => {
                        let removed = self.validate_double_spending_transaction(transaction, &double_spends[0])?.mtx.tx.clone();
                        for double_spend in double_spends.iter().skip(1) {
                            // Validate the feerate threshold is passed for all double spends
                            self.validate_double_spending_transaction(transaction, double_spend)?;
                        }
                        // We apply consequences such as removal only after we fully validate against all double spends
                        for double_spend in double_spends {
                            self.remove_transaction(
                                &double_spend.owner_id,
                                true,
                                TxRemovalReason::ReplacedByFee,
                                format!("by {}", transaction.id()).as_str(),
                            )?;
                        }
                        Ok(Some(removed))
                    }
                }
            }

            RbfPolicy::Mandatory => {
                let double_spends = self.transaction_pool.get_double_spend_transaction_ids(transaction);
                match double_spends.len() {
                    0 => Err(RuleError::RejectRbfNoDoubleSpend),
                    1 => {
                        let removed = self.validate_double_spending_transaction(transaction, &double_spends[0])?.mtx.tx.clone();
                        self.remove_transaction(
                            &double_spends[0].owner_id,
                            true,
                            TxRemovalReason::ReplacedByFee,
                            format!("by {}", transaction.id()).as_str(),
                        )?;
                        Ok(Some(removed))
                    }
                    _ => Err(RuleError::RejectRbfTooManyDoubleSpendingTransactions),
                }
            }
        }
    }

    fn get_double_spend_conflict(&self, double_spend: &DoubleSpend) -> RuleResult<MempoolConflict> {
        let owner = &self.transaction_pool.get_double_spend_owner(double_spend)?.mtx;
        match (owner.calculated_fee, owner.calculated_non_contextual_masses) {
            (Some(fee), Some(non_contextual)) => {
                let mass = Mass::new(non_contextual, ContextualMasses::new(owner.tx.storage_mass()))
                    .normalized_max(&self.config.mempool_mass_cofactors);
                Ok(MempoolConflict { outpoint: double_spend.outpoint, transaction_id: double_spend.owner_id, fee, mass })
            }
            // A validated mempool transaction should have both fee and mass populated.
            _ => Err(double_spend.into()),
        }
    }

    pub(crate) fn enrich_double_spend_error(&self, err: RuleError) -> RuleError {
        if let RuleError::RejectDoubleSpendInMempool(outpoint, owner_id) = err
            && let Ok(conflict) = self.get_double_spend_conflict(&DoubleSpend::new(outpoint, owner_id))
        {
            return RuleError::RejectMempoolConflictWithFee { conflict, feerate_too_low: false };
        }
        err
    }

    fn validate_double_spending_transaction<'a>(
        &'a self,
        transaction: &MutableTransaction,
        double_spend: &DoubleSpend,
    ) -> RuleResult<&'a MempoolTransaction> {
        let owner = self.transaction_pool.get_double_spend_owner(double_spend)?;
        let cofactors = self.config.mempool_mass_cofactors;
        if let (Some(transaction_feerate), Some(double_spend_feerate)) =
            (transaction.calculated_feerate(&cofactors), owner.mtx.calculated_feerate(&cofactors))
        {
            if transaction_feerate > double_spend_feerate {
                return Ok(owner);
            } else {
                return Err(double_spend.into());
            }
        }
        // Getting here is unexpected since both txs should be populated with
        // fee and mass at this stage but nonetheless we fail gracefully
        Err(double_spend.into())
    }
}
